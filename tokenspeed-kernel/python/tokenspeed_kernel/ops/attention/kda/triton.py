# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, Songlin Yang, Yu Zhang,
# Zhiyuan Li
#
# The adapters in this file preserve the NVIDIA KDA implementations behind one
# public kernel contract.

"""Registered adapters for KDA implementations."""

from __future__ import annotations

from collections.abc import Callable

import torch
from tokenspeed_kernel.ops.attention.kda import (
    KdaOutputNorm,
    KdaPreconvRing,
    KdaPrefillResult,
    KdaRetainedRecords,
    _opt_in_validated,
    _split_verify_beta,
    apply_kda_output_norm,
    check_kda_split_verify_extents,
)
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_DENSE_HALF_SIGNATURES = format_signatures(
    ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
)


@register_kernel(
    "attention",
    "kda_verify_conv_update",
    name="triton_kda_verify_conv_update",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=_DENSE_HALF_SIGNATURES,
    priority=Priority.SPECIALIZED,
    traits={
        "paged_state": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
        "split_producers": frozenset({True}),
    },
)
@_opt_in_validated
def triton_kda_verify_conv_update(
    mixed_qkv: torch.Tensor,
    conv_weights: torch.Tensor,
    read_indices: torch.Tensor,
    *,
    live_indices: torch.Tensor,
    preconv: KdaPreconvRing,
    record_slots: torch.Tensor,
    page_count: int,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    query_start_loc: torch.Tensor,
    bias: torch.Tensor | None = None,
    _validated: bool = False,
) -> torch.Tensor:
    """Materialize the shared split-verify convolution producer.

    ``_validated`` is internal (see ``kda_verify_conv_update``).
    """
    from tokenspeed_kernel.ops.attention.kda._triton.recurrent import (
        fused_kda_verify_conv_update,
    )

    return fused_kda_verify_conv_update(
        mixed_qkv,
        conv_weights,
        read_indices,
        live_indices=live_indices,
        preconv=preconv,
        record_slots=record_slots,
        page_count=page_count,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        query_start_loc=query_start_loc,
        bias=bias,
        _validated=_validated,
    )


@register_kernel(
    "attention",
    "kda_fused_paged_verify",
    name="triton_nvidia_kda_fused_paged_verify_split",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=_DENSE_HALF_SIGNATURES,
    # Serving enables this producer arrangement only with compatible recovery.
    priority=Priority.SPECIALIZED + 1,
    traits={
        "paged_state": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
        "split_producers": frozenset({True}),
        "retained_history": frozenset({True}),
    },
)
@_opt_in_validated
def triton_nvidia_kda_fused_paged_verify_split(
    mixed_qkv: torch.Tensor,
    conv_weights: torch.Tensor,
    f_a_out: torch.Tensor,
    f_b_weight: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
    retained_records: KdaRetainedRecords,
    output_norm: KdaOutputNorm | None,
    g_raw: torch.Tensor | None = None,
    conv_qkv: torch.Tensor | None = None,
    _validated: bool = False,
) -> torch.Tensor:
    """Run target verify with split convolution and gate producers.

    Without conv_qkv, the convolution producer runs here on
    retained_records.preconv, which must not share storage with any other
    operand (ValueError before any launch); with it, the producer that made
    it already read and wrote the ring, and retained_records.preconv is None.
    Either way every operand the verify and the output norm read must fit
    the convolved tokens (check_kda_split_verify_extents), checked before
    any launch. A ``[rows, num_heads]`` beta padded past those tokens
    contributes its first rows.

    ``_validated`` is internal: a caller that already ran both checks on
    these operands, with the producer's when it ran one (the runtime's and
    CuTe's split routes), sets it so they do not run twice. Direct callers
    leave it False and get every check.
    """
    records = retained_records
    from tokenspeed_kernel.ops.attention.kda import _attention_format_signature
    from tokenspeed_kernel.selection import select_kernel

    if (conv_qkv is None) == (records.preconv is None):
        raise ValueError(
            "split KDA verify takes the pre-convolution ring exactly when it "
            "runs the convolution producer"
        )
    tokens = mixed_qkv.shape[0] if conv_qkv is None else conv_qkv.shape[0]
    if not _validated:
        check_kda_split_verify_extents(
            tokens,
            num_heads,
            head_dim,
            g_raw=g_raw,
            f_a_out=f_a_out,
            f_b_weight=f_b_weight,
            beta_logits=beta_logits,
            A_log=A_log,
            dt_bias=dt_bias,
            state_pool=state_pool,
            read_indices=read_indices,
            history=records.history,
            query_start_loc=records.query_start_loc,
            draft_token_num=draft_token_num,
            device=(mixed_qkv if conv_qkv is None else conv_qkv).device,
            output_norm=output_norm,
            # The convolution producer's operands, when it runs here.
            mixed_qkv=mixed_qkv if conv_qkv is None else None,
            conv_weights=conv_weights if conv_qkv is None else None,
            preconv=records.preconv,
        )
        if conv_qkv is None:
            # The producer writes the ring before this verify reads the
            # checkpoint and records, which its own check cannot see.
            records.preconv.check_verify_storage(
                mixed_qkv,
                conv_weights,
                f_a_out,
                f_b_weight,
                beta_logits,
                A_log,
                dt_bias,
                g_raw,
                state_pool,
                read_indices,
                records.query_start_loc,
                history=records.history,
                output_norm=output_norm,
            )
    if g_raw is None:
        g_raw = torch.nn.functional.linear(f_a_out, f_b_weight)
    if conv_qkv is None:
        conv_qkv = triton_kda_verify_conv_update(
            mixed_qkv,
            conv_weights,
            read_indices,
            live_indices=records.history.live_state_indices,
            preconv=records.preconv,
            record_slots=records.history.record_slots,
            page_count=state_pool.shape[0],
            num_heads=num_heads,
            head_dim=head_dim,
            draft_token_num=draft_token_num,
            query_start_loc=records.query_start_loc,
            bias=None,
            # Checked above (or by the caller) with the producer's operands.
            _validated=True,
        )
    q, k, v = (
        part.view(1, -1, num_heads, head_dim) for part in conv_qkv.chunk(3, dim=-1)
    )
    verify = select_kernel(
        "attention",
        "kda_recoverssm_verify",
        _attention_format_signature(q=q, k=k, v=v),
        traits={
            "paged_state": True,
            "recurrent_layout": "v_major",
            "head_dim": head_dim,
            "spec_query_len": draft_token_num,
            "state_dtype": state_pool.dtype,
        },
    )
    out = verify(
        q,
        k,
        v,
        g_raw.view_as(q),
        _split_verify_beta(beta_logits, tokens, num_heads),
        A_log,
        dt_bias,
        checkpoint_state=state_pool[:, :num_heads],
        retained_history=retained_records.history,
        query_start_loc=records.query_start_loc,
        state_indices=read_indices,
        spec_query_len=draft_token_num,
        lower_bound=lower_bound,
        out=torch.empty_like(v),
    )
    return apply_kda_output_norm(out, output_norm)


def _nvidia_kda_prefill(
    implementation: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_raw: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    lower_bound: float | None,
    **implementation_kwargs,
) -> KdaPrefillResult:
    out, final_state = implementation(
        q,
        k,
        v,
        g_raw,
        beta_logits,
        A_log,
        dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        lower_bound=lower_bound,
        beta_is_logit=True,
        **implementation_kwargs,
    )
    return KdaPrefillResult(out, final_state)


@register_kernel(
    "attention",
    "kda_paged_prefill",
    name="triton_nvidia_kda_paged_prefill",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=_DENSE_HALF_SIGNATURES,
    priority=Priority.PERFORMANT,
    traits={"recurrent_layout": frozenset({"k_major"})},
)
def triton_nvidia_kda_paged_prefill(**kwargs) -> KdaPrefillResult:
    from tokenspeed_kernel.ops.attention.kda._triton.fla import (
        kda_chunk_prefill,
    )

    # The host boundaries feed FLA's chunk-index prep so it plans without a
    # stream-synchronizing D2H read of the varlen boundaries.
    return _nvidia_kda_prefill(kda_chunk_prefill, **kwargs)


# Re-exported: the runtime's state backends plan their verify and commit pages
# through the Triton solution (mamba, KDA and Qwen4 PLE backends).
from tokenspeed_kernel.ops.attention.kda._triton.state_pages import (  # noqa: E402, F401
    commit_state_pages,
    verify_state_blocks,
    verify_state_groups,
)


@register_kernel(
    "attention",
    "kda_retained_commit",
    name="triton_nvidia_kda_batched_retained_commit",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=_DENSE_HALF_SIGNATURES,
    priority=Priority.SPECIALIZED,
    traits={
        "batched_layers": frozenset({True}),
        "retained_history": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
    },
)
def triton_nvidia_kda_batched_retained_commit(**kwargs) -> None:
    """Commit packed convolution windows across layers, then publish counts."""
    from tokenspeed_kernel.ops.attention.kda._retained import batched_commit

    batched_commit(**kwargs)


@register_kernel(
    "attention",
    "kda_retained_prepare",
    name="triton_kda_batched_retained_prepare",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=_DENSE_HALF_SIGNATURES,
    priority=Priority.SPECIALIZED,
    traits={
        "batched_layers": frozenset({True}),
        "retained_history": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
    },
)
def triton_kda_batched_retained_prepare(**kwargs) -> None:
    """Ready every layer's live pages for verify; the counts stay as they are."""
    from tokenspeed_kernel.ops.attention.kda._retained import batched_prepare

    batched_prepare(**kwargs)


@register_kernel(
    "attention",
    "kda_retained_materialize",
    name="triton_nvidia_kda_batched_retained_materialize",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=_DENSE_HALF_SIGNATURES,
    priority=Priority.SPECIALIZED,
    traits={
        "batched_layers": frozenset({True}),
        "retained_history": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
    },
)
def triton_nvidia_kda_batched_retained_materialize(**kwargs) -> None:
    """Fold every layer's retracted victim records into their pages in one launch."""
    from tokenspeed_kernel.ops.attention.kda._retained import batched_materialize

    batched_materialize(**kwargs)
