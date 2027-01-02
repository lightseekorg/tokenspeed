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

"""TRT-LLM CuTe DSL paged MQA for FP8 and MXFP4 index keys.

Replicated decode registers the paged scheduler and scorer under one solution.
KV-parallel decode scores local pages and returns candidates for the merge.
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.attention.dsa import (
    MXFP4_INDEX_QUERY_FORMAT,
    SLOT_ORDERS,
    DSADecodeTopKConfig,
    DSAIndexCandidatePages,
    ScheduledIndexCandidates,
)
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    combine_topk_weights,
    mxfp4_scoring_weights,
    quantize_index_query_weights,
)
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import gvr_index_candidates
from tokenspeed_kernel.ops.attention.dsa.paged_topk import (
    DETERMINISTIC_DECODE_DTYPES,
    PAGED_DECODE_TOPK_FEATURES,
    decode_topk_policy,
    paged_decode_topk,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import index_k_scale_ue8m0
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_paged_mqa = None
if (
    current_platform().is_blackwell
    and current_platform().arch_version.minor in (0, 3, 7)
    and has_optional_package("cutlass", "cuda", "cuda.bindings")
):
    from tokenspeed_kernel.thirdparty.cute_dsl import paged_mqa_logits as _paged_mqa

_TRTLLM_CUTEDSL_CAPABILITY = CapabilityRequirement(
    min_arch_version=ArchVersion(10, 0),
    max_arch_version=ArchVersion(10, 7),
    vendors=frozenset({"nvidia"}),
)
# TODO: Extend beyond 32 index heads once the plan and both scorers cover
# every decode width, including H=64 with 5-8 rows per request.
_TRTLLM_DECODE_GEOMETRY = {
    "index_heads": frozenset({32}),
    "page_size": frozenset({64}),
    "q_len": frozenset(range(1, 9)),
}
_TRTLLM_PAGED_TRAITS = {
    "index_heads": _TRTLLM_DECODE_GEOMETRY["index_heads"],
    "page_size": _TRTLLM_DECODE_GEOMETRY["page_size"],
    "head_dim": frozenset({128}),
    "index_k_layout": frozenset({"packed"}),
    "logits_dtype": frozenset({torch.float32, torch.bfloat16}),
    "topk": frozenset({512, 1024, 2048}),
}
_TRTLLM_TOPK_TRAITS = {
    **_TRTLLM_PAGED_TRAITS,
    "q_len": _TRTLLM_DECODE_GEOMETRY["q_len"],
    "deterministic_logits_dtype": DETERMINISTIC_DECODE_DTYPES,
}
_TRTLLM_MXFP4_ROW_BYTES = 68
_TRTLLM_FP8_ROW_BYTES = 132


_FP8_DECODE_SIGNATURES = frozenset(
    format_signature(
        q=dense_tensor_format(q_dtype),
        weights=dense_tensor_format(weights_dtype),
    )
    for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
    for weights_dtype in (torch.float32, torch.bfloat16)
)


def _validate_fp8_inputs(
    q: torch.Tensor, weights: torch.Tensor, softmax_scale: float
) -> None:
    if q.dtype == torch.float8_e4m3fn:
        if (
            softmax_scale != 1.0
            or weights.dtype not in (torch.float32, torch.bfloat16)
            or weights.shape != q.shape[:2]
            or weights.device != q.device
            or not (q.is_contiguous() and weights.is_contiguous())
        ):
            raise ValueError(
                "E4M3 queries take unit scales: contiguous queries and folded "
                "FP32 or BF16 weights [tokens, heads] on the same device, softmax_scale=1"
            )
    elif q.dtype != torch.bfloat16:
        raise TypeError(f"Expected BF16 or E4M3 index queries, got {q.dtype}")


def _prepare_fp8_decode_inputs(
    q: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    logits_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 queries and scaled head weights in the scorer's precision."""
    _validate_fp8_inputs(q, weights, softmax_scale)
    if q.dtype == torch.float8_e4m3fn:
        # The fused writer already emits the TMA element type. Only callers
        # supplying a different weight precision need a conversion.
        return q, weights.to(logits_dtype)
    return quantize_index_query_weights(
        q,
        weights,
        softmax_scale,
        weights_out=torch.empty(weights.shape, dtype=logits_dtype, device=q.device),
    )


def _trtllm_arch_tag() -> str:
    v = current_platform().arch_version
    return f"sm_{v.major}{v.minor}a"


def _trtllm_paged_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    q_scales: torch.Tensor | None,
    index_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    page_size: int,
    q_len_per_req: int,
    logits_dtype: torch.dtype,
    schedule_meta: torch.Tensor,
) -> torch.Tensor:
    """Score prepared queries against full or compact per-request page tables."""
    mxfp4 = q_scales is not None
    row_bytes = _TRTLLM_MXFP4_ROW_BYTES if mxfp4 else _TRTLLM_FP8_ROW_BYTES
    kv_pages = index_k_cache.view(-1, page_size * row_bytes)
    score_kwargs = dict(
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        max_seq_len=block_table.shape[1] * page_size,
        logits_dtype=logits_dtype,
        # One CTA per interval of the schedule, including reduced grids.
        num_sms=schedule_meta.shape[0] - 1,
        enable_pdl=pdl_enabled(),
        arch=_trtllm_arch_tag(),
        schedule_meta=schedule_meta,
    )
    if mxfp4:
        return _paged_mqa.fp4_paged_mqa_logits(
            q.contiguous(),
            q_scales.contiguous(),
            kv_pages,
            weights,
            block_table,
            seq_lens,
            num_atoms=1,
            **score_kwargs,
        )
    return _paged_mqa.fp8_paged_mqa_logits(
        q,
        kv_pages,
        weights,
        block_table,
        seq_lens,
        kv_scale_is_ue8m0=index_k_scale_ue8m0(),
        **score_kwargs,
    )


if _paged_mqa is not None:

    @register_kernel(
        "attention",
        "dsa_plan",
        name="trtllm_cutedsl_dsa_plan",
        solution="trtllm_cutedsl",
        capability=_TRTLLM_CUTEDSL_CAPABILITY,
        signatures=frozenset({format_signature()}),
        traits={"page_size": _TRTLLM_DECODE_GEOMETRY["page_size"]},
    )
    def _trtllm_decode_schedule(
        *,
        seq_lens_2d: torch.Tensor,
        config: DSADecodeTopKConfig,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        # GVR emits the full prefix without consulting scores for short rows.
        use_gvr, _ = decode_topk_policy(
            config.logits_dtype,
            slot_order=config.slot_order,
            batch_invariant=config.batch_invariant,
        )
        return _paged_schedule(seq_lens_2d, config.topk if use_gvr else 0, out)

    def _paged_schedule(
        seq_lens_2d: torch.Tensor,
        skip_scoring_up_to: int,
        out: torch.Tensor | None,
        *,
        num_sms: int | None = None,
    ) -> torch.Tensor:
        """A complete 32-head window shares one KV pass, including Q=8."""
        return _paged_mqa.compute_paged_mqa_schedule(
            seq_lens_2d[:, -1],
            num_sms=current_platform().sm_count if num_sms is None else num_sms,
            num_atoms=1,
            next_n_atom=seq_lens_2d.shape[1],
            skip_scoring_up_to=skip_scoring_up_to,
            enable_pdl=pdl_enabled(),
            arch=_trtllm_arch_tag(),
            out=out,
        )

    def _trtllm_decode_score(
        q: torch.Tensor,
        weights: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        *,
        index_k_cache: torch.Tensor,
        q_scales: torch.Tensor | None,
        index_k_format: str | None,
        seq_lens_2d: torch.Tensor | None,
        page_size: int,
        q_len_per_req: int,
        topk: int,
        softmax_scale: float,
        logits_dtype: torch.dtype,
        plan: object | None,
    ) -> torch.Tensor | None:
        del seq_lens_2d
        if not isinstance(plan, torch.Tensor):
            raise TypeError("TRT-LLM DSA decode requires a schedule tensor")
        if (
            plan.device != seq_lens.device
            or plan.shape != (current_platform().sm_count + 1, 2)
            or plan.dtype != torch.int32
            or not plan.is_contiguous()
        ):
            raise ValueError("TRT-LLM DSA schedule does not match the decode geometry")
        if block_table.shape[1] * page_size <= topk:
            if index_k_format != "mxfp4":
                _validate_fp8_inputs(q, weights, softmax_scale)
            return None
        if index_k_format == "mxfp4":
            weights = mxfp4_scoring_weights(weights, softmax_scale, logits_dtype)
        else:
            q, weights = _prepare_fp8_decode_inputs(
                q, weights, softmax_scale, logits_dtype
            )
        return _trtllm_paged_logits(
            q,
            weights,
            q_scales,
            index_k_cache,
            block_table,
            seq_lens,
            page_size=page_size,
            q_len_per_req=q_len_per_req,
            logits_dtype=logits_dtype,
            schedule_meta=plan,
        )

    trtllm_cutedsl_dsa_decode_topk = functools.partial(
        paged_decode_topk, _trtllm_decode_score
    )

    register_kernel(
        "attention",
        "dsa_decode_topk",
        name="trtllm_cutedsl_dsa_decode_topk_mxfp4",
        solution="trtllm_cutedsl",
        features=PAGED_DECODE_TOPK_FEATURES,
        capability=_TRTLLM_CUTEDSL_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    q=MXFP4_INDEX_QUERY_FORMAT,
                    weights=dense_tensor_format(weights_dtype),
                )
                for weights_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        traits={
            **_TRTLLM_TOPK_TRAITS,
            "slot_order": frozenset({"selection"}),
            "index_k_format": frozenset({"mxfp4"}),
        },
        priority=Priority.SPECIALIZED,
    )(trtllm_cutedsl_dsa_decode_topk)
    register_kernel(
        "attention",
        "dsa_decode_topk",
        name="trtllm_cutedsl_dsa_decode_topk_fp8",
        solution="trtllm_cutedsl",
        features=PAGED_DECODE_TOPK_FEATURES | {"folded_query_weights"},
        capability=_TRTLLM_CUTEDSL_CAPABILITY,
        signatures=_FP8_DECODE_SIGNATURES,
        traits={
            **_TRTLLM_TOPK_TRAITS,
            "slot_order": (
                frozenset(SLOT_ORDERS)
                if DETERMINISTIC_DECODE_DTYPES
                else frozenset({"selection"})
            ),
            "index_k_format": frozenset({"fp8_scaled"}),
        },
        priority=Priority.SPECIALIZED,
    )(trtllm_cutedsl_dsa_decode_topk)

    # KV-parallel decode reuses the paged scorer on compact local pages.
    _CANDIDATE_TRAITS = {
        **_TRTLLM_PAGED_TRAITS,
        "query_group_size": _TRTLLM_DECODE_GEOMETRY["q_len"],
    }

    def _trtllm_candidate_schedule(
        pages: DSAIndexCandidatePages,
        *,
        page_size: int,
    ) -> torch.Tensor:
        # Short local shards may still compete in a global top-k.
        return _paged_schedule(
            pages.lengths.view(-1, pages.query_group_size),
            skip_scoring_up_to=0,
            out=None,
        )

    def _trtllm_candidate_logits(
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        pages: DSAIndexCandidatePages,
        *,
        query_group_size: int,
        page_size: int,
        softmax_scale: float,
        logits_dtype: torch.dtype,
        q_scales: torch.Tensor | None,
        schedule: torch.Tensor,
    ) -> torch.Tensor:
        """Score compact KVP pages for either local or multicast selection."""
        if q_scales is None:
            q, weights = _prepare_fp8_decode_inputs(
                q, weights, softmax_scale, logits_dtype
            )
        elif q.dtype == torch.float8_e4m3fn:
            # Per-head E4M3 scales fold into the weights, as the decode front folds them.
            folded = torch.empty(weights.shape, dtype=logits_dtype, device=q.device)
            scales = q_scales.contiguous()
            weights = combine_topk_weights(weights, scales, softmax_scale, out=folded)
            q_scales = None
        else:
            weights = mxfp4_scoring_weights(weights, softmax_scale, logits_dtype)
        # Only scoring shares pages. Selection uses every row's local length.
        group = query_group_size
        table = pages.pages[group - 1 :: group]
        ends = pages.lengths[group - 1 :: group, 0]
        return _trtllm_paged_logits(
            q,
            weights,
            q_scales,
            index_k_cache,
            table,
            ends,
            page_size=page_size,
            q_len_per_req=group,
            logits_dtype=logits_dtype,
            schedule_meta=schedule,
        )

    def _trtllm_index_candidates(
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        pages: DSAIndexCandidatePages,
        *,
        row_lengths: torch.Tensor,
        query_group_size: int,
        page_size: int,
        topk: int,
        softmax_scale: float,
        scores_out: torch.Tensor | None,
        logits_dtype: torch.dtype,
        q_scales: torch.Tensor | None,
        schedule: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score compact KVP pages with the paged decode scorer, then select locally."""
        logits = _trtllm_candidate_logits(
            q,
            weights,
            index_k_cache,
            pages,
            query_group_size=query_group_size,
            page_size=page_size,
            softmax_scale=softmax_scale,
            logits_dtype=logits_dtype,
            q_scales=q_scales,
            schedule=schedule,
        )
        return gvr_index_candidates(
            logits,
            pages.positions,
            pages.lengths,
            row_lengths,
            page_size=page_size,
            topk=topk,
            initial_tokens=0,
            local_tokens=0,
            scores_out=scores_out,
            zero_scores_when_all_keys_fit=True,
        )

    trtllm_cutedsl_dsa_decode_index_candidates = ScheduledIndexCandidates(
        plan=_trtllm_candidate_schedule, score=_trtllm_index_candidates
    )
    register_kernel(
        "attention",
        "dsa_decode_index_candidates",
        name="trtllm_cutedsl_dsa_decode_index_candidates_fp8",
        solution="trtllm_cutedsl",
        capability=_TRTLLM_CUTEDSL_CAPABILITY,
        # BF16 queries, or E4M3 ones with per-head scales or with them folded.
        signatures=frozenset(
            format_signature(q=dense_tensor_format(dtype))
            for dtype in (torch.bfloat16, torch.float8_e4m3fn)
        ),
        features=frozenset({"folded_query_weights"}),
        traits={
            **_CANDIDATE_TRAITS,
            "index_k_format": frozenset({"fp8_scaled"}),
        },
        # Prefer the shared paged scorer over the K3-specific FP8 scorer.
        priority=Priority.SPECIALIZED + 1,
    )(trtllm_cutedsl_dsa_decode_index_candidates)
    register_kernel(
        "attention",
        "dsa_decode_index_candidates",
        name="trtllm_cutedsl_dsa_decode_index_candidates_mxfp4",
        solution="trtllm_cutedsl",
        capability=_TRTLLM_CUTEDSL_CAPABILITY,
        signatures=frozenset({format_signature(q=MXFP4_INDEX_QUERY_FORMAT)}),
        traits={
            **_CANDIDATE_TRAITS,
            "index_k_format": frozenset({"mxfp4"}),
        },
        priority=Priority.SPECIALIZED,
    )(trtllm_cutedsl_dsa_decode_index_candidates)
