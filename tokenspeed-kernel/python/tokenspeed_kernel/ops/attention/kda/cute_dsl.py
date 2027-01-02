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

"""FlashInfer CuTe KDA prefill and in-tree CuTe verify/commit kernels.

Prefill reads token-strided Q/K/V and native V-major FP32 state. Its device
plan uses live sequence boundaries for eager execution and capacity replay.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.attention.kda import (
    KdaOutputNorm,
    KdaPrefillCapacity,
    KdaPrefillResult,
    KdaRetainedHistory,
    KdaRetainedRecords,
    kda_verify_conv_update,
)
from tokenspeed_kernel.ops.attention.kda.triton import (
    _nvidia_kda_prefill,
    triton_nvidia_kda_fused_paged_verify_split,
)
from tokenspeed_kernel.ops.attention.kda.vllm_recoverssm import (
    vllm_triton_kda_recoverssm_verify,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.flashinfer.kda import cutedsl_kda_prefill
from tokenspeed_kernel.thirdparty.flashinfer.kda_plan import (
    KdaPrefillPlan,
    build_kda_prefill_plan,
)
from tokenspeed_kernel.thirdparty.flashinfer.kda_segments import (
    cutedsl_kda_segment_prefill,
    kda_segment_scan_splits,
)

_SUPPORTED_ARCHES = frozenset(
    {ArchVersion(10, 0), ArchVersion(10, 3), ArchVersion(10, 7)}
)


def cutedsl_kda_supported() -> bool:
    """Whether the current platform supports the FlashInfer CuTe KDA kernel."""
    platform = current_platform()
    return (
        platform.is_nvidia
        and platform.arch_version in _SUPPORTED_ARCHES
        and has_optional_package("flashinfer", "cutlass", "quack")
    )


__all__ = ["cutedsl_kda_chunk_prefill", "cutedsl_kda_supported"]


@register_kernel(
    "attention",
    "kda_paged_prefill",
    name="cutedsl_kda_nvidia_paged_prefill",
    solution="cutedsl_kda",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
    priority=Priority.SPECIALIZED,
    traits={
        "prefill_capacity": frozenset({True}),
        "prefill_plan": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
    },
)
def cutedsl_kda_nvidia_paged_prefill(
    *,
    capacity: KdaPrefillCapacity | None,
    plan: KdaPrefillPlan | None,
    plan_layer: int,
    **kwargs,
) -> KdaPrefillResult:
    """Use tensor extent and live boundaries after the facade admits capacity."""
    return _nvidia_kda_prefill(
        cutedsl_kda_chunk_prefill,
        plan=plan,
        plan_layer=plan_layer,
        scan=cutedsl_kda_prefill,
        **kwargs,
    )


@register_kernel(
    "attention",
    "kda_paged_prefill",
    name="cutedsl_kda_nvidia_segment_paged_prefill",
    solution="cutedsl_kda",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
    # Above the serial chain, which scans the batches it cannot split.
    priority=Priority.SPECIALIZED + 1,
    traits={
        "prefill_capacity": frozenset({True}),
        "prefill_plan": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
    },
)
def cutedsl_kda_nvidia_segment_paged_prefill(
    *,
    capacity: KdaPrefillCapacity | None,
    plan: KdaPrefillPlan | None,
    plan_layer: int,
    **kwargs,
) -> KdaPrefillResult:
    """Split long sequences into segments scanned side by side, then combined.

    Batches that would not split run exactly the serial chain, so this kernel
    serves every shape the serial chain does with the same plan and traits.
    Exact-length calls decide from their host lengths; a capacity shape, which
    replays other lengths, decides from its shape.

    Args:
        capacity: The capacity shape a captured prefill replays, or None for an
            exact-length call.
        plan: The per-forward KDA prefill plan, holding the segment schedule.
        plan_layer: This layer's index into the plan's per-layer state.
        **kwargs: The serial chain's inputs, passed through unchanged: ``q``,
            ``k``, ``v``, the gate and beta inputs, the initial state and
            ``cu_seqlens`` with its host copy ``cu_seqlens_cpu``.

    Returns:
        The prefill output and each sequence's final state, as the serial
        chain returns them.
    """
    q = kwargs["q"]
    splits = kda_segment_scan_splits(
        kwargs["cu_seqlens_cpu"],
        heads=q.shape[2],
        total_tokens=q.shape[1],
        live=capacity is None,
        device=q.device,
    )
    return _nvidia_kda_prefill(
        cutedsl_kda_chunk_prefill,
        plan=plan,
        plan_layer=plan_layer,
        scan=cutedsl_kda_segment_prefill if splits else cutedsl_kda_prefill,
        **kwargs,
    )


def cutedsl_kda_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_raw: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    *,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    lower_bound: float | None = None,
    beta_is_logit: bool = True,
    plan: KdaPrefillPlan | None,
    plan_layer: int,
    scan: Callable[..., tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scan BF16 Q/K/V views with FlashInfer's CuTe kernels.

    Inputs use [B, T, H, 128]; gate is BF16/FP32 and raw BF16 beta logits
    may be token-strided with dense heads. State uses FP32 [sequences, H, V, K].
    Packed inputs have B=1 and device sequence boundaries; fixed batches
    flatten without copying.
    The CPU boundary mirror is retained for the shared facade contract;
    this backend plans from device boundaries without a D2H. ``plan`` is a
    ``build_kda_prefill_plan`` shared by the batch's layers, ``plan_layer``
    this launch's row in it; without one, this call builds its own.
    ``scan`` is ``cutedsl_kda_prefill`` or ``cutedsl_kda_segment_prefill``.
    Returns BF16 output and a separate FP32 final state.
    """
    if not beta_is_logit:
        raise ValueError("cutedsl_kda_chunk_prefill requires raw beta logits")
    if lower_bound is None or lower_bound >= 0:
        raise ValueError("CuteDSL KDA requires a negative safe-gate bound")
    if dt_bias is None:
        raise ValueError("cutedsl_kda_chunk_prefill requires dt_bias")
    batch, tokens, heads, dim = q.shape
    if dim != 128 or v.shape != q.shape or q.dtype != torch.bfloat16:
        raise ValueError("FlashInfer CuTe KDA requires matching BF16 Q/K/V with D=128")
    if cu_seqlens is None:
        cu_seqlens = (
            torch.arange(batch + 1, device=q.device, dtype=torch.int64) * tokens
        )
        q, k, v, g_raw = (
            t.view(1, batch * tokens, heads, dim) for t in (q, k, v, g_raw)
        )
        beta = beta.view(1, batch * tokens, heads)
    if (heads > 1 and beta.stride(-1) != 1) or (
        beta.size(1) > 1 and beta.stride(1) < heads
    ):
        raise ValueError("CuTe KDA beta requires dense heads and non-overlapping rows")
    sequences = cu_seqlens.numel() - 1
    if initial_state is None:
        initial_state = torch.zeros(
            sequences, heads, dim, dim, dtype=torch.float32, device=q.device
        )
    cu_seqlens = cu_seqlens.to(torch.int64)
    if plan is None:
        plan = build_kda_prefill_plan(cu_seqlens, heads=heads, layers=1)
    out, final_state = scan(
        q,
        k,
        v,
        g_raw,
        beta,
        A_log,
        dt_bias,
        initial_state=initial_state.float().contiguous(),
        cu_seqlens=cu_seqlens,
        lower_bound=lower_bound,
        plan=plan,
        plan_layer=plan_layer,
    )
    return out.view(batch, tokens, heads, dim), final_state


def _split_producer_verify(
    mixed_qkv: torch.Tensor,
    conv_weights: torch.Tensor,
    f_a_out: torch.Tensor | None,
    f_b_weight: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    g_raw: torch.Tensor | None,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
    retained_records: KdaRetainedRecords,
    output_norm: KdaOutputNorm | None,
) -> torch.Tensor:
    """Run split conv/gate producers then CuTe DSL retained verify."""
    if g_raw is None:
        g_raw = torch.nn.functional.linear(f_a_out, f_b_weight)
    conv_qkv = kda_verify_conv_update(
        mixed_qkv,
        conv_weights,
        read_indices,
        live_indices=retained_records.history.live_state_indices,
        qkv_ring=retained_records.qkv_ring,
        record_slots=retained_records.history.record_slots,
        page_count=state_pool.shape[0],
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        recurrent_layout="v_major",
        query_start_loc=retained_records.query_start_loc,
    )
    return triton_nvidia_kda_fused_paged_verify_split(
        mixed_qkv,
        conv_weights,
        f_a_out,
        f_b_weight,
        beta_logits,
        A_log,
        dt_bias,
        state_pool=state_pool,
        read_indices=read_indices,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        lower_bound=lower_bound,
        retained_records=replace(retained_records, qkv_ring=None),
        output_norm=output_norm,
        g_raw=g_raw,
        conv_qkv=conv_qkv,
    )


if current_platform().is_nvidia and has_optional_package("cutlass", "quack"):
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.fused_verify_window import (
        fused_verify_window_serves,
    )

    @register_kernel(
        "attention",
        "kda_recoverssm_verify",
        name="cute_dsl_kda_recoverssm_verify",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim_align": frozenset({32}),
            "head_dim_max": frozenset({128}),
            "spec_query_len_max": frozenset({16}),
            "paged_state": frozenset({True}),
            "recurrent_layout": frozenset({"v_major"}),
            "state_dtype": frozenset({torch.float32, torch.bfloat16}),
        },
    )
    def cute_dsl_kda_recoverssm_verify(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        *,
        checkpoint_state: torch.Tensor,
        retained_history: KdaRetainedHistory,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        spec_query_len: int,
        lower_bound: float | None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Verify candidates and save current-window recovery records.

        Same contract as ``vllm_triton_kda_recoverssm_verify``: q/k/v and raw_g
        pack tokens as [1, tokens, heads, dim] with dense heads, raw_beta omits
        the final dim, and A_log and dt_bias parameterize the gate. lower_bound
        selects the bounded gate, or None the softplus gate. checkpoint_state
        uses [page, head, value, key]; state_indices selects request pages,
        with pages <= 0 marking padding, and query_start_loc gives packed-token
        offsets for windows of at most spec_query_len tokens. retained_history
        owns FP32 correction, normalized key and multiplicative decay records
        and writes candidates after each request slot's accepted length.

        Inputs the CuTe DSL kernel cannot address run the Triton verify
        instead: token rows or state not 16-byte aligned, state tiles that are
        not dense, strided indices or record channels, a strided one-element
        A_log, and positive lower bounds.

        Returns out after writing candidates. Dense pages and accepted lengths
        stay unchanged: the round's batched prepare readied the live bases.
        """
        from tokenspeed_kernel.ops.attention.kda._cute_dsl.recoverssm_verify import (
            recoverssm_verify,
            recoverssm_verify_supported,
        )

        if not recoverssm_verify_supported(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            checkpoint_state,
            retained_history,
            query_start_loc,
            state_indices,
            spec_query_len,
            lower_bound,
            out,
        ):
            return vllm_triton_kda_recoverssm_verify(
                q,
                k,
                v,
                raw_g,
                raw_beta,
                A_log,
                dt_bias,
                checkpoint_state=checkpoint_state,
                retained_history=retained_history,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                spec_query_len=spec_query_len,
                lower_bound=lower_bound,
                out=out,
            )
        return recoverssm_verify(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound=lower_bound,
            checkpoint_state=checkpoint_state,
            retained_history=retained_history,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            spec_query_len=spec_query_len,
            out=out,
        )

    @register_kernel(
        "attention",
        "kda_fused_paged_verify",
        name="cute_dsl_kda_fused_paged_verify_step",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        # Above the window kernel, which also admits one-token windows.
        priority=Priority.SPECIALIZED + 3,
        traits={
            # A bound, so callers that do not state the window never select it.
            "head_dim": frozenset({128}),
            "head_dim": frozenset({128}),
            "spec_query_len_max": frozenset({1}),
            "paged_state": frozenset({True}),
            "recurrent_layout": frozenset({"v_major"}),
            "retained_history": frozenset({True}),
            "split_producers": frozenset({False}),
        },
    )
    def cute_dsl_kda_fused_paged_verify_step(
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
        retained_records: KdaRetainedRecords | None,
        output_norm: KdaOutputNorm | None,
        g_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """CuTe DSL 1-token fused verify entry; falls back to split producers when unsupported."""
        from tokenspeed_kernel.ops.attention.kda._cute_dsl.fused_verify_step import (
            fused_verify_step,
            fused_verify_step_supported,
        )

        if retained_records is None or retained_records.qkv_ring is None:
            raise ValueError(
                "fused verify step requires records with a pre-convolution ring"
            )
        if draft_token_num != 1:
            raise ValueError(
                f"fused verify step takes one-token windows, got {draft_token_num}"
            )
        batch = read_indices.shape[0]
        rows = batch * draft_token_num
        mixed_qkv = mixed_qkv[:rows]
        f_a_out = None if f_a_out is None else f_a_out[:rows]
        beta_logits = beta_logits[:rows]
        query_start_loc = retained_records.query_start_loc[: batch + 1]
        if g_raw is not None or not fused_verify_step_supported(
            mixed_qkv,
            conv_weights,
            retained_records.qkv_ring,
            f_a_out,
            f_b_weight,
            beta_logits,
            A_log,
            dt_bias,
            state_pool[:, :num_heads],
            retained_records.history,
            query_start_loc,
            read_indices,
            num_heads,
            head_dim,
            lower_bound,
        ):
            return _split_producer_verify(
                mixed_qkv,
                conv_weights,
                f_a_out,
                f_b_weight,
                beta_logits,
                A_log,
                dt_bias,
                g_raw=g_raw,
                state_pool=state_pool,
                read_indices=read_indices,
                num_heads=num_heads,
                head_dim=head_dim,
                draft_token_num=draft_token_num,
                lower_bound=lower_bound,
                retained_records=replace(
                    retained_records, query_start_loc=query_start_loc
                ),
                output_norm=output_norm,
            )
        out = torch.empty(
            1, rows, num_heads, head_dim, dtype=mixed_qkv.dtype, device=mixed_qkv.device
        )
        fused_verify_step(
            mixed_qkv,
            conv_weights,
            retained_records.qkv_ring,
            f_a_out,
            f_b_weight,
            beta_logits,
            A_log,
            dt_bias,
            lower_bound,
            state_pool[:, :num_heads],
            retained_records.history,
            query_start_loc,
            read_indices,
            num_heads,
            head_dim,
            out.view(rows, num_heads * head_dim),
            output_norm,
            # fused_verify_step_supported held above for these operands.
            _validated=True,
        )
        return out if output_norm is None else out.view(rows, num_heads * head_dim)

    @register_kernel(
        "attention",
        "kda_fused_paged_verify",
        name="cute_dsl_kda_fused_paged_verify_window",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        # Below the one-token kernel, above the split producers.
        priority=Priority.SPECIALIZED + 2,
        traits={
            "head_dim": frozenset({128}),
            "spec_query_len_max": frozenset({16}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        fused_verify_window_serves,
                        "batch_size",
                        "num_heads",
                        "spec_query_len",
                    )
                }
            ),
            "paged_state": frozenset({True}),
            "recurrent_layout": frozenset({"v_major"}),
            "retained_history": frozenset({True}),
            "split_producers": frozenset({False}),
        },
    )
    def cute_dsl_kda_fused_paged_verify_window(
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
        retained_records: KdaRetainedRecords | None,
        output_norm: KdaOutputNorm | None,
        g_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """CuTe DSL multi-token fused verify entry; falls back to split producers when unsupported."""
        from tokenspeed_kernel.ops.attention.kda._cute_dsl.fused_verify_window import (
            fused_verify_window,
            fused_verify_window_supported,
        )

        if retained_records is None or retained_records.qkv_ring is None:
            raise ValueError(
                "fused verify window requires records with a pre-convolution ring"
            )
        batch = read_indices.shape[0]
        rows = batch * draft_token_num
        mixed_qkv = mixed_qkv[:rows]
        f_a_out = None if f_a_out is None else f_a_out[:rows]
        beta_logits = beta_logits[:rows]
        query_start_loc = retained_records.query_start_loc[: batch + 1]
        if g_raw is not None or not fused_verify_window_supported(
            mixed_qkv,
            conv_weights,
            retained_records.qkv_ring,
            f_a_out,
            f_b_weight,
            beta_logits,
            A_log,
            dt_bias,
            state_pool[:, :num_heads],
            retained_records.history,
            query_start_loc,
            read_indices,
            num_heads,
            head_dim,
            draft_token_num,
            lower_bound,
        ):
            return _split_producer_verify(
                mixed_qkv,
                conv_weights,
                f_a_out,
                f_b_weight,
                beta_logits,
                A_log,
                dt_bias,
                g_raw=g_raw,
                state_pool=state_pool,
                read_indices=read_indices,
                num_heads=num_heads,
                head_dim=head_dim,
                draft_token_num=draft_token_num,
                lower_bound=lower_bound,
                retained_records=replace(
                    retained_records, query_start_loc=query_start_loc
                ),
                output_norm=output_norm,
            )
        out = torch.empty(
            1, rows, num_heads, head_dim, dtype=mixed_qkv.dtype, device=mixed_qkv.device
        )
        fused_verify_window(
            mixed_qkv,
            conv_weights,
            retained_records.qkv_ring,
            f_a_out,
            f_b_weight,
            beta_logits,
            A_log,
            dt_bias,
            lower_bound,
            state_pool[:, :num_heads],
            retained_records.history,
            query_start_loc,
            read_indices,
            num_heads,
            head_dim,
            draft_token_num,
            out.view(rows, num_heads * head_dim),
            output_norm,
            # fused_verify_window_supported held above for these operands.
            _validated=True,
        )
        return out if output_norm is None else out.view(rows, num_heads * head_dim)
