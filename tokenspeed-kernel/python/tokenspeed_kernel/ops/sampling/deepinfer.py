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


"""Bind the DeepInfer sampler before graph capture, through the kernel registry."""

from dataclasses import replace
from functools import partial

import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import KernelPlan, SelectedKernel, select_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)

for _solution, _name, _module, _fn, _capability in (
    (
        "cute_dsl",
        "cute_dsl_deepinfer_sample",
        "tokenspeed_kernel.thirdparty.cute_dsl.deepinfer.sampling",
        "cute_dsl_deepinfer_sample",
        CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=ArchVersion(10, 7),
        ),
    ),
    (
        "triton",
        "triton_deepinfer_sample",
        "tokenspeed_kernel.thirdparty.deepinfer.triton.sampling",
        "triton_deepinfer_sample",
        CapabilityRequirement(vendors=frozenset({"amd"})),
    ),
    (
        "triton",
        "triton_deepinfer_sample_ascend",
        "tokenspeed_kernel.ops.sampling.triton.deepinfer_ascend",
        "triton_deepinfer_sample_ascend",
        CapabilityRequirement(vendors=frozenset({"ascend"})),
    ),
):
    register_kernel(
        "sampling",
        "deepinfer_sample",
        name=_name,
        solution=_solution,
        capability=_capability,
        signatures=format_signatures("logits", "dense", {torch.float32}),
        features={"batch_invariant", "cuda_graph"},
        priority=Priority.PERFORMANT,
    )(ImportRef(_module, _fn))


def plan_deepinfer(
    device: torch.device,
    vocab: int,
    width: int,
    *,
    max_rows: int | None = None,
) -> KernelPlan:
    """Select and prepare DeepInfer's ordinary and speculative samplers.

    Args:
        device: Device holding all sampling inputs and the immutable math table.
        vocab: Positive, static full vocabulary width.
        width: Positive, static verification width, including the bonus row.
        max_rows: Optional upper bound on rows per launch (for example
            ``max_bs * width``), validated against backend launch limits at
            construction time when supplied.

    Returns:
        A plan whose kernel returns int32 token IDs, FP32 filtered probabilities,
        and optional bool acceptance. Its inputs are contiguous FP32 logits,
        temperatures and TopP, int32 TopK, int64 seeds and logical positions;
        optional keyword-only draft_probs, draft_ids and verify are supplied
        together. eos_token_id is required; max_gaps optionally supplies Min-P
        bounds. The full tensor and numerical contract is in sampling/README.md.

    Construct the plan inside the memory saver's CPU-backed runtime_states
    region: it owns the immutable 768-byte Triton exponential table. No device
    table is cached globally. CuTe compilation stores code and fake tensors only.
    """
    if vocab <= 0 or width <= 0:
        raise ValueError("DeepInfer vocabulary and verification width must be positive")
    if max_rows is not None and max_rows <= 0:
        raise ValueError("DeepInfer max_rows must be positive")
    if device.type not in ("cuda", "npu"):
        raise ValueError("DeepInfer requires a supported NVIDIA, AMD or Ascend device")
    plan = KernelPlan.select(
        "sampling",
        "deepinfer_sample",
        format_signature(logits=dense_tensor_format(torch.float32)),
        features=frozenset({"batch_invariant", "cuda_graph"}),
        static_traits={},
        variable_traits=frozenset(),
        declared_traits=frozenset(),
        solution=None,
        ignore_layout=False,
    )
    if plan.spec.solution == "cute_dsl":
        from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer.sampling import (
            compile_sampling,
        )

        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        compile_sampling(index, vocab, False)
        if width > 1:
            compile_sampling(index, vocab, True)
    elif plan.spec.name == "triton_deepinfer_sample_ascend":
        from tokenspeed_kernel.ops.sampling.triton.deepinfer_ascend import (
            _MAX_CORE_DIM,
        )

        if device.type == "npu" and max_rows is not None and max_rows > _MAX_CORE_DIM:
            raise ValueError(
                f"Ascend DeepInfer supports at most {_MAX_CORE_DIM} rows per launch; "
                f"got max_rows={max_rows}"
            )
    else:
        from tokenspeed_kernel.thirdparty.deepinfer.triton._math import (
            EXP2_COEFFICIENTS,
        )
        from tokenspeed_kernel.thirdparty.deepinfer.triton.sampling import (
            _MAX_CORE_DIM,
        )

        if device.type == "npu" and max_rows is not None and max_rows > _MAX_CORE_DIM:
            raise ValueError(
                f"Ascend DeepInfer supports at most {_MAX_CORE_DIM} rows per launch; "
                f"got max_rows={max_rows}"
            )
        table = torch.tensor(EXP2_COEFFICIENTS, device=device, dtype=torch.int32)
        run = partial(plan.kernel.impl, table=table)
        plan = replace(plan, kernel=SelectedKernel(plan.kernel.name, run))
    return plan


def _ensure_deepinfer_helper_kernels() -> None:
    import tokenspeed_kernel.ops.sampling.torch  # noqa: F401
    import tokenspeed_kernel.ops.sampling.triton.deepinfer_ops  # noqa: F401


def _select_deepinfer_helper(op_name: str, arg_name: str, tensor: torch.Tensor):
    _ensure_deepinfer_helper_kernels()
    return select_kernel(
        "sampling",
        op_name,
        format_signature(**{arg_name: dense_tensor_format(tensor.dtype)}),
        features=frozenset({"batch_invariant", "cuda_graph"}),
        solution="torch" if tensor.device.type == "cpu" else None,
    )


def deepinfer_prepare_target_scores(
    logits: torch.Tensor,
    row_slots: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    rep_pen_pool: torch.Tensor,
    freq_pen_pool: torch.Tensor,
    pres_pen_pool: torch.Tensor,
    has_bias_pool: torch.Tensor,
    *,
    candidates: torch.Tensor | None,
    owners: torch.Tensor | None,
    local_cols: torch.Tensor | None,
    width: int,
    sanitize: bool,
) -> torch.Tensor:
    """Cast target logits to FP32, apply active penalties/bias, and optionally sanitize.

    Rows whose request slot carries default penalties (rep=1, freq=0, pres=0)
    skip reading ``counts``, and rows with ``has_bias_pool[slot] == False``
    skip reading ``logit_bias``.
    """
    kernel = _select_deepinfer_helper(
        "deepinfer_prepare_target_scores", "logits", logits
    )
    return kernel(
        logits,
        row_slots,
        counts,
        logit_bias,
        rep_pen_pool,
        freq_pen_pool,
        pres_pen_pool,
        has_bias_pool,
        candidates=candidates,
        owners=owners,
        local_cols=local_cols,
        width=width,
        sanitize=sanitize,
    )


def deepinfer_prepare_verify_meta(
    temp_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    min_p_gap_pool: torch.Tensor,
    slots: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    *,
    extend_lengths: torch.Tensor | None,
    candidates: torch.Tensor | None,
    table: torch.Tensor | None,
    owners: torch.Tensor | None,
    local_cols: torch.Tensor | None,
    live: torch.Tensor | None,
    widths: torch.Tensor | None,
    rows: int,
    width: int,
    vocab_size: int,
):
    """Build per-row slots, sampling parameters, positions, draft IDs, and verify flags."""
    kernel = _select_deepinfer_helper(
        "deepinfer_prepare_verify_meta", "temp_pool", temp_pool
    )
    return kernel(
        temp_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        min_p_gap_pool,
        slots,
        valid_cache_lengths,
        extend_lengths=extend_lengths,
        candidates=candidates,
        table=table,
        owners=owners,
        local_cols=local_cols,
        live=live,
        widths=widths,
        rows=rows,
        width=width,
        vocab_size=vocab_size,
    )


def deepinfer_gather_draft_probs(
    table: torch.Tensor,
    row_slots: torch.Tensor,
    verify: torch.Tensor,
    *,
    local_cols: torch.Tensor | None,
    width: int,
) -> torch.Tensor:
    """Gather contiguous FP32 draft probability rows for active verify rows only."""
    kernel = _select_deepinfer_helper("deepinfer_gather_draft_probs", "table", table)
    return kernel(table, row_slots, verify, local_cols=local_cols, width=width)


def deepinfer_finalize_verify(
    ids: torch.Tensor,
    *,
    accepted: torch.Tensor | None,
    verify: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    tokens_out: torch.Tensor,
    lengths_out: torch.Tensor,
    bs: int,
    width: int,
) -> None:
    """Populate predict tokens and accepted lengths prior to TP broadcast."""
    kernel = _select_deepinfer_helper("deepinfer_finalize_verify", "ids", ids)
    kernel(
        ids,
        accepted=accepted,
        verify=verify,
        query_start_loc=query_start_loc,
        tokens_out=tokens_out,
        lengths_out=lengths_out,
        bs=bs,
        width=width,
    )


def deepinfer_commit_counts(
    counts: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    sample_count_weights: torch.Tensor,
    *,
    accept_index_out: torch.Tensor | None,
    batch_row_offset: int,
    width: int,
    mask_unemitted_tokens: bool,
) -> None:
    """Mask unemitted packed tokens, populate accept_index, and update counts."""
    kernel = _select_deepinfer_helper("deepinfer_commit_counts", "counts", counts)
    kernel(
        counts,
        slots,
        tokens,
        lengths,
        sample_count_weights,
        accept_index_out=accept_index_out,
        batch_row_offset=batch_row_offset,
        width=width,
        mask_unemitted_tokens=mask_unemitted_tokens,
    )


def deepinfer_gather_pool_params(
    temp_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    min_p_gap_pool: torch.Tensor,
    slots: torch.Tensor,
    *,
    seed_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather per-row sampling parameters from request pools in one launch."""
    kernel = _select_deepinfer_helper(
        "deepinfer_gather_pool_params", "temp_pool", temp_pool
    )
    return kernel(
        temp_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        min_p_gap_pool,
        slots,
        seed_offset=seed_offset,
    )


def deepinfer_prepare_draft_logits(
    logits: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    out_logits: torch.Tensor | None,
    row_flags: torch.Tensor | None,
    base_positions: torch.Tensor | None,
    step_positions: torch.Tensor | None,
    pos_delta: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast/add optional Markov bias into contiguous FP32 logits and mask NaN/+inf rows."""
    kernel = _select_deepinfer_helper(
        "deepinfer_prepare_draft_logits", "logits", logits
    )
    return kernel(
        logits,
        bias=bias,
        out_logits=out_logits,
        row_flags=row_flags,
        base_positions=base_positions,
        step_positions=step_positions,
        pos_delta=pos_delta,
    )


def deepinfer_publish_draft_probs(
    probs: torch.Tensor,
    row_flags: torch.Tensor,
    write_slots: torch.Tensor,
    table: torch.Tensor,
    *,
    step_offset: int,
    ids: torch.Tensor | None,
    out_ids: torch.Tensor | None,
) -> None:
    """Clamp/zero invalid draft probabilities and scatter live rows into draft_probs."""
    kernel = _select_deepinfer_helper("deepinfer_publish_draft_probs", "probs", probs)
    kernel(
        probs,
        row_flags,
        write_slots,
        table,
        step_offset=step_offset,
        ids=ids,
        out_ids=out_ids,
    )


def deepinfer_sanitize_draft_probs_inplace(
    probs: torch.Tensor, row_flags: torch.Tensor
) -> None:
    """Clamp draft probabilities to <= 1.0 and zero invalid rows in place."""
    kernel = _select_deepinfer_helper(
        "deepinfer_sanitize_draft_probs_inplace", "probs", probs
    )
    kernel(probs, row_flags)
