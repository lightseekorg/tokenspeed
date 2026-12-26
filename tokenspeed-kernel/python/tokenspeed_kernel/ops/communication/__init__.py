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

"""Public communication-kernel interfaces."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.allreduce_fusion import (
    AllReduceFusionPattern,
    AllReduceFusionWorkspace,
    DeferredExpertRows,
    allreduce_fusion,
    allreduce_fusion_supported,
    create_allreduce_fusion_workspace,
)
from tokenspeed_kernel.ops.communication.trtllm import (
    allgather_dual_rmsnorm as _allgather_dual_rmsnorm,
)
from tokenspeed_kernel.ops.communication.trtllm import (
    allreduce_lane_latent_norm as _allreduce_lane_latent_norm,
)
from tokenspeed_kernel.ops.communication.trtllm import (
    allreduce_residual_rmsnorm as _allreduce_residual_rmsnorm,
)
from tokenspeed_kernel.ops.communication.trtllm import (
    allreduce_sandwich_rmsnorm as _allreduce_sandwich_rmsnorm,
)
from tokenspeed_kernel.ops.communication.trtllm import (
    reducescatter_residual_rmsnorm as _reducescatter_residual_rmsnorm,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled

_ALLREDUCE_FUSION_LANE: torch.Tensor | None = None


def allreduce_fusion_lane(
    like: torch.Tensor,
    width: int,
    *,
    enabled: bool = True,
) -> torch.Tensor | None:
    """Return a persistent one-row lane when fused all-reduce can use it.

    Args:
        like: Tensor providing the row count, dtype, and device.
        width: Width of the fused reduction lane.
        enabled: Whether the caller prepared fused all-reduce support.

    Returns:
        A zero-initialized ``[1, width]`` lane, or ``None`` when this invocation
        should use the ordinary reduction path.
    """

    if not enabled or like.ndim != 2 or like.shape[0] != 1:
        return None
    global _ALLREDUCE_FUSION_LANE
    lane = _ALLREDUCE_FUSION_LANE
    if (
        lane is None
        or lane.dtype != like.dtype
        or lane.device != like.device
        or lane.shape != (1, width)
    ):
        lane = torch.zeros(1, width, dtype=like.dtype, device=like.device)
        _ALLREDUCE_FUSION_LANE = lane
    return lane


def allreduce_lane_latent_norm_supported(
    lane: torch.Tensor,
    *,
    enabled: bool = True,
) -> bool:
    """Return whether this invocation can use the fused lane-norm epilogue."""

    return enabled and lane.ndim == 2 and lane.shape[0] == 1


def prepare_allreduce_fusion(
    *,
    rank: int,
    group: dist.ProcessGroup,
    max_token_num: int,
    hidden_dim: int,
    use_fp32_lamport: bool = False,
) -> bool:
    """Prepare the selected fused-all-reduce implementation for graph capture."""

    if not current_platform().is_nvidia:
        return False
    from tokenspeed_kernel.ops.communication.trtllm import (
        ensure_workspace_initialized,
    )

    return bool(
        ensure_workspace_initialized(
            rank=rank,
            group=group,
            max_token_num=max_token_num,
            hidden_dim=hidden_dim,
            use_fp32_lamport=use_fp32_lamport,
        )
    )


def allreduce_lane_latent_norm(
    lane: torch.Tensor,
    gamma: torch.Tensor,
    latent_width: int,
    *,
    rank: int,
    group: dist.ProcessGroup,
    eps: float,
    max_token_num: int,
    trigger_completion_at_end: bool = False,
) -> torch.Tensor:
    """Reduce a routed/shared lane and normalize its routed prefix."""

    return _allreduce_lane_latent_norm(
        lane,
        gamma,
        latent_width,
        rank=rank,
        group=group,
        eps=eps,
        max_token_num=max_token_num,
        launch_with_pdl=pdl_enabled(),
        trigger_completion_at_end=trigger_completion_at_end,
    )


def _iris_ar_rmsnorm_state(
    group: dist.ProcessGroup, rank: int, max_token_num: int, hidden_dim: int
):
    """The group's BF16 Iris all-reduce + RMSNorm state, created on first use.

    Collective on creation: every rank of the group first reaches it in the
    same call, before graph capture.
    """
    from tokenspeed_kernel.ops.communication import iris as iris_ops

    key = (id(group), max_token_num, hidden_dim, torch.bfloat16)
    state = iris_ops.IRIS_AR_RMSNORM_STATES.get(key)
    if state is None:
        state = iris_ops.create_iris_ar_rmsnorm_state(
            group=group,
            rank_in_group=rank,
            max_token_num=max_token_num,
            hidden_dim=hidden_dim,
            dtype=torch.bfloat16,
        )
        iris_ops.IRIS_AR_RMSNORM_STATES[key] = state
    return state


def prepare_iris_prefill_all_reduce(
    group: dist.ProcessGroup,
    hidden_dim: int,
    max_prefill_rows: int,
    max_fused_rows: int,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Prepare an exact BF16 pull two-shot beside the row-owned norm.

    Args:
        group: The group that owns the replicated rows.
        hidden_dim: Number of columns in a BF16 activation row.
        max_prefill_rows: Maximum rows in a staged prefill reduction.
        max_fused_rows: Row limit of the existing fused norm.

    Returns:
        A callable that reduces a BF16 tensor into local storage. Its buffers
        come from the shared Iris heap. Returns None if the group or row
        width does not support both kernels.
    """
    if not current_platform().is_cdna4:
        return None
    from tokenspeed_kernel.ops.communication._iris import MIN_HEAP_BYTES
    from tokenspeed_kernel.ops.communication._iris.all_reduce import StagedPullTwoShot
    from tokenspeed_kernel.ops.communication.iris import (
        IRIS_AR_RMSNORM_STATES,
        _use_two_stage_plain,
        create_iris_heap,
        iris_lamport_residual_rmsnorm_supported,
        reserve_iris_heap,
    )

    if not (
        _use_two_stage_plain(group.size(), hidden_dim, torch.bfloat16)
        and iris_lamport_residual_rmsnorm_supported(
            group.size(), hidden_dim, torch.bfloat16
        )
    ):
        return None
    staged_bytes = StagedPullTwoShot.heap_bytes(
        max_prefill_rows * hidden_dim, group.size(), torch.bfloat16
    )
    key = (id(group), max_fused_rows, hidden_dim, torch.bfloat16)
    # The minimum heap keeps half of its room for the other users. A draft
    # model reuses the state of its target, whose heap no longer grows.
    if key not in IRIS_AR_RMSNORM_STATES and staged_bytes > MIN_HEAP_BYTES // 2:
        reserve_iris_heap(f"prefill_two_shot{key[:3]}", staged_bytes)
    create_iris_heap()
    state = _iris_ar_rmsnorm_state(group, group.rank(), max_fused_rows, hidden_dim)
    return state.prepare_prefill_all_reduce(max_prefill_rows).reduce_rank_ordered


def quantized_allreduce_residual_rmsnorm_heap_bytes(
    world_size: int, max_token_num: int, hidden_dim: int, group_size: int
) -> int:
    """Symmetric heap bytes of ``prepare_quantized_allreduce_residual_rmsnorm``,
    to reserve (``iris.reserve_iris_heap``) before the Iris heap exists."""
    from tokenspeed_kernel.ops.communication import iris as iris_ops

    return iris_ops.iris_quantized_residual_rmsnorm_heap_bytes(
        world_size, max_token_num, hidden_dim, group_size
    )


def prepare_quantized_allreduce_residual_rmsnorm(
    *,
    rank: int,
    group: dist.ProcessGroup,
    max_token_num: int,
    hidden_dim: int,
    quantization: str,
    group_size: int,
) -> None:
    """Prepare ``quantized_allreduce_residual_rmsnorm`` for a group and width.

    Collective over ``group``, before graph capture, once the Iris heap
    exists with the reserved room
    (``quantized_allreduce_residual_rmsnorm_heap_bytes``).

    Raises:
        ValueError: The device, group size or width has no such kernel
            (gfx950, TP4/TP8, see ``QuantizedResidualRMSNorm.supported``).
    """
    from tokenspeed_kernel.ops.communication import iris as iris_ops

    if not iris_ops.iris_quantized_residual_rmsnorm_supported(
        group.size(), hidden_dim, group_size
    ):
        raise ValueError(
            f"no quantized all-reduce + RMSNorm for {group.size()} ranks, width "
            f"{hidden_dim}, group {group_size} on {current_platform()}"
        )
    key = (id(group), hidden_dim, quantization, group_size)
    if key not in iris_ops.IRIS_QUANTIZED_AR_RMSNORM_STATES:
        iris_ops.IRIS_QUANTIZED_AR_RMSNORM_STATES[key] = (
            iris_ops.prepare_iris_quantized_residual_rmsnorm(
                group, rank, max_token_num, hidden_dim, quantization, group_size
            )
        )


def quantized_allreduce_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    eps: float,
    *,
    quantization: str,
    group_size: int,
    fp8_out: torch.Tensor | None,
    fp8_scales_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``allreduce_residual_rmsnorm`` with quantized payloads, for rows past
    the exact fused kernels' range (prefill chunks).

    The group sum is taken over payloads encoded per ``group_size``
    elements as ``quantization`` (``"int8"`` or ``"fp8"`` E4M3, FP32
    scales) in both halves of a two-shot exchange; every rank adds the same
    decoded sum, rounded to BF16, to its residual, so the residual streams
    stay identical across ranks. See ``_iris/quantized_residual_rmsnorm.py``
    for the arithmetic. Needs ``prepare_quantized_allreduce_residual_rmsnorm``.

    Args:
        input_tensor: Contiguous BF16 ``[tokens, hidden]`` partial.
        residual: Contiguous BF16 ``[tokens, hidden]`` residual.
        weight: ``[hidden]`` RMSNorm weight.
        group: The tensor-parallel group the partials are summed over.
        eps: RMSNorm epsilon.
        quantization: Payload format the group was prepared with.
        group_size: Elements per scale the group was prepared with.
        fp8_out: Contiguous ``torch.float8_e4m3fn [tokens, hidden]``
            destination of the BF16 norm output quantized per 128-column
            group (as for ``allreduce_residual_rmsnorm``), or None.
        fp8_scales_out: Its contiguous FP32 ``[tokens, hidden // 128]``
            scales, given exactly when ``fp8_out`` is.

    Returns:
        ``(norm_out, residual_out)`` as new BF16 tensors.

    Raises:
        KeyError: The group was not prepared for this width and format.
    """
    from tokenspeed_kernel.ops.communication import iris as iris_ops

    state = iris_ops.IRIS_QUANTIZED_AR_RMSNORM_STATES[
        (id(group), input_tensor.shape[1], quantization, group_size)
    ]
    return state.run(
        input_tensor,
        residual,
        weight,
        eps,
        fp8_out=fp8_out,
        fp8_scales_out=fp8_scales_out,
    )


def quantized_moe_combine_allreduce_residual_rmsnorm(
    route_outputs: torch.Tensor,
    route_weights: torch.Tensor,
    shared_outputs: torch.Tensor | None,
    residual: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    eps: float,
    *,
    quantization: str,
    group_size: int,
    fp8_out: torch.Tensor | None,
    fp8_scales_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``quantized_allreduce_residual_rmsnorm`` on the finalize of a MoE
    layer's deferred routes, folded into the kernel's read of the partial.

    The partial is the finalize of a ``moe.apply`` kernel declaring
    ``deferred_finalize_is_slot_sum`` (FP32 top-k slot-order sum, one FMA per
    route, rounded to BF16), plus the shared expert's rows of the routed
    launch added and rounded again: bitwise
    ``activation.triton.moe_finalize_add_shared`` followed by
    ``quantized_allreduce_residual_rmsnorm``, without the finalize launch.
    Needs ``prepare_quantized_allreduce_residual_rmsnorm``.

    Args:
        route_outputs: BF16 ``[tokens * top_k, hidden]`` route rows in token
            order (row ``token * top_k + slot``), every row defined (dropped
            routes hold zeros), contiguous.
        route_weights: FP32 ``[tokens, top_k]`` route weights, contiguous.
        shared_outputs: BF16 ``[tokens, hidden]`` shared-expert rows,
            contiguous, or None.
        residual, weight, group, eps, quantization, group_size, fp8_out,
        fp8_scales_out: As for ``quantized_allreduce_residual_rmsnorm``.

    Returns:
        ``(norm_out, residual_out)`` as new BF16 tensors.

    Raises:
        KeyError: The group was not prepared for this width and format.
    """
    from tokenspeed_kernel.ops.communication import iris as iris_ops

    state = iris_ops.IRIS_QUANTIZED_AR_RMSNORM_STATES[
        (id(group), residual.shape[1], quantization, group_size)
    ]
    return state.run_moe_combine(
        route_outputs,
        route_weights,
        shared_outputs,
        residual,
        weight,
        eps,
        fp8_out=fp8_out,
        fp8_scales_out=fp8_scales_out,
    )


def moe_combine_allreduce_residual_rmsnorm(
    route_outputs: torch.Tensor,
    route_weights: torch.Tensor,
    shared_outputs: torch.Tensor | None,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    group: dist.ProcessGroup,
    eps: float,
    max_token_num: int,
    *,
    fp8_out: torch.Tensor | None = None,
    fp8_scales_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """All-reduce a MoE layer's finalized routes, add the residual, RMSNorm.

    ``allreduce_residual_rmsnorm`` on the finalize of this rank's deferred MoE
    routes, folded into the all-reduce kernel's read of the partial: the
    routes of a ``moe.apply`` kernel declaring ``deferred_finalize_is_slot_sum``
    (FP32 top-k slot-order sum, one FMA per route, rounded to BF16), plus the
    shared expert's rows of the routed launch added and rounded again. Bitwise
    ``activation.triton.moe_finalize_add_shared`` followed by
    ``allreduce_residual_rmsnorm``, one launch less.

    Args:
        route_outputs: BF16 ``[tokens * top_k, hidden]`` route rows in token
            order (row ``token * top_k + slot``), every row defined (dropped
            routes hold zeros), contiguous.
        route_weights: FP32 ``[tokens, top_k]`` route weights, contiguous.
        shared_outputs: BF16 ``[tokens, hidden]`` shared-expert rows,
            contiguous, or None.
        residual: BF16 ``[tokens, hidden]`` residual, contiguous.
        weight: ``[hidden]`` RMSNorm weight.
        rank: This rank's index in ``group``.
        group: The tensor-parallel group the partials are summed over.
        eps: RMSNorm epsilon.
        max_token_num: The group's fused all-reduce capacity, as passed to
            ``allreduce_residual_rmsnorm`` (it keys the shared state).
        fp8_out: Optional FP8 output of the norm, as for
            ``allreduce_residual_rmsnorm``; when served, the kernel's
            epilogue fills it in the same launch.
        fp8_scales_out: Its scales, as for ``allreduce_residual_rmsnorm``.

    Returns:
        ``(norm_out, residual_out)``, or None when no fused kernel serves
        the group and width (only the row-owned Iris kernel on gfx950,
        TP4/TP8, does): the FP8 outputs are then untouched, and the caller
        combines and takes ``allreduce_residual_rmsnorm``.
    """
    if not current_platform().is_amd:
        return None
    from tokenspeed_kernel.ops.communication import iris as iris_ops

    tokens, hidden_dim = residual.shape
    iris_ops.check_fp8_group_outputs(tokens, hidden_dim, fp8_out, fp8_scales_out)
    if (
        group.size() <= 1
        or tokens > max_token_num
        or residual.dtype != torch.bfloat16
        or not residual.is_contiguous()
    ):
        return None
    state = _iris_ar_rmsnorm_state(group, rank, max_token_num, hidden_dim)
    if not state.supports_moe_combine:
        return None
    return iris_ops.iris_moe_combine_allreduce_residual_rmsnorm(
        state,
        route_outputs,
        route_weights,
        shared_outputs,
        residual,
        weight,
        eps,
        fp8_out=fp8_out,
        fp8_scales_out=fp8_scales_out,
    )


def allreduce_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    group: dist.ProcessGroup,
    eps: float = 1e-6,
    max_token_num: int = 2048,
    use_oneshot: bool | None = None,
    trigger_completion_at_end: bool = False,
    fp32_acc: bool = False,
    block_quant_fp8: bool = False,
    residual_reduce_scattered: bool = False,
    has_partial_norm_out: bool = False,
    max_sm_to_use: int | None = None,
    *,
    fp8_out: torch.Tensor | None = None,
    fp8_scales_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused all-reduce, residual addition, and RMS normalization.

    Returns ``(norm_out, residual_out, ...)``, or Nones when no fused kernel
    serves the call (the caller then runs the unfused path).

    ``fp8_out`` (contiguous ``torch.float8_e4m3fn [tokens, hidden]``) and
    ``fp8_scales_out`` (contiguous FP32 ``[tokens, hidden // 128]`` or UE8M0
    uint8 ``[tokens, hidden // 32]``), given together and supported on AMD
    only, also receive the BF16 ``norm_out`` quantized per column group,
    bitwise as the standalone token-group quantizer writes it
    (``iris.fp8_group_quantize_into``):
    the activation of a following FP8 block-scale GEMM. The row-owned Iris
    kernel (gfx950, TP4/TP8) writes them in its own launch; the other Iris
    routes and the symmetric-memory Triton fallback run that quantizer on
    their norm output. When the call is not served they are untouched.
    Unlike ``block_quant_fp8``, which replaces the BF16 output, they come in
    addition to it; the two are exclusive. None means no FP8 output.
    """

    fp8_requested = fp8_out is not None or fp8_scales_out is not None
    if fp8_requested and block_quant_fp8:
        raise ValueError("fp8_out and block_quant_fp8 are exclusive")
    if current_platform().is_amd:
        if (
            block_quant_fp8
            or residual_reduce_scattered
            or has_partial_norm_out
            or input_tensor.dim() != 2
            or residual is None
        ):
            return None, None, None, None
        from tokenspeed_kernel.ops.communication import iris as iris_ops

        token_num, hidden_dim = input_tensor.shape
        fp8 = iris_ops.check_fp8_group_outputs(
            token_num, hidden_dim, fp8_out, fp8_scales_out
        )
        if (
            input_tensor.is_cuda
            and residual.is_cuda
            and weight.is_cuda
            and input_tensor.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
            and input_tensor.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and input_tensor.shape == residual.shape
            and weight.shape == (hidden_dim,)
            and group.size() > 1
            and token_num <= max_token_num
        ):
            state = _iris_ar_rmsnorm_state(group, rank, max_token_num, hidden_dim)
            norm_out, residual_out = iris_ops.iris_allreduce_residual_rmsnorm(
                state,
                input_tensor=input_tensor,
                residual=residual,
                weight=weight,
                eps=eps,
                fp8_out=fp8_out,
                fp8_scales_out=fp8_scales_out,
            )
            return norm_out, residual_out, None, None
        from tokenspeed_kernel.ops.communication.triton import (
            symm_allreduce_residual_rmsnorm,
        )

        result = symm_allreduce_residual_rmsnorm(
            input_tensor=input_tensor,
            residual=residual,
            weight=weight,
            rank=rank,
            group=group,
            eps=eps,
            max_token_num=max_token_num,
            use_oneshot=use_oneshot,
            trigger_completion_at_end=trigger_completion_at_end,
            fp32_acc=fp32_acc,
            block_quant_fp8=block_quant_fp8,
            residual_reduce_scattered=residual_reduce_scattered,
            has_partial_norm_out=has_partial_norm_out,
            max_sm_to_use=max_sm_to_use,
            launch_with_pdl=False,
        )
        if fp8 and result[0] is not None:
            # The symmetric-memory kernel has no FP8 epilogue.
            iris_ops.fp8_group_quantize_into(
                result[0].contiguous(), fp8_out, fp8_scales_out
            )
        return result
    if fp8_requested:
        raise NotImplementedError("FP8 group outputs are served on AMD only")
    return _allreduce_residual_rmsnorm(
        input_tensor=input_tensor,
        residual=residual,
        weight=weight,
        rank=rank,
        group=group,
        eps=eps,
        max_token_num=max_token_num,
        use_oneshot=use_oneshot,
        trigger_completion_at_end=trigger_completion_at_end,
        fp32_acc=fp32_acc,
        block_quant_fp8=block_quant_fp8,
        residual_reduce_scattered=residual_reduce_scattered,
        has_partial_norm_out=has_partial_norm_out,
        max_sm_to_use=max_sm_to_use,
        launch_with_pdl=pdl_enabled(),
    )


def allreduce_sandwich_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    group: dist.ProcessGroup,
    *,
    eps: float,
    x_scale: float | None = None,
    residual_scale: float | None = None,
    max_token_num: int = 2048,
    token_fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """All-reduce a sublayer partial and run a pre/post ("sandwich") norm
    boundary on the sum in one launch.

    ``a = rmsnorm(all_reduce(input_tensor), post_weight, eps)``, then
    ``rmsnorm(a, weight, eps, residual=residual, round_residual_sum_bf16=True,
    x_scale=x_scale, residual_scale=residual_scale)``: the same operations and
    BF16 rounding points as those unfused calls, the sums of squares reduced
    in another order. Returns ``(norm_out, residual_out)``, or None when no
    fused kernel serves the call (nothing is launched; the caller runs the
    unfused calls). ``token_fp8_out=(codes, scales)`` (contiguous FP8 E4M3
    ``[T, H]``, FP32 ``[T, 1]``) also writes ``norm_out`` quantized per token
    in the same launch, as ``rmsnorm``'s ``token_fp8_out`` does.
    """

    if not current_platform().is_nvidia:
        return None
    fp8_kwargs = {} if token_fp8_out is None else {"token_fp8_out": token_fp8_out}
    return _allreduce_sandwich_rmsnorm(
        input_tensor,
        residual,
        post_weight,
        weight,
        rank,
        group,
        eps=eps,
        x_scale=x_scale,
        residual_scale=residual_scale,
        max_token_num=max_token_num,
        launch_with_pdl=pdl_enabled(),
        **fp8_kwargs,
        norm_out_bf16=True,
    )


def reducescatter_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    group: dist.ProcessGroup,
    eps: float = 1e-6,
    max_token_num: int = 2048,
    use_oneshot: bool | None = None,
    trigger_completion_at_end: bool = False,
    fp32_acc: bool = False,
    block_quant_fp8: bool = False,
    add_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fused reduce-scatter, residual addition, and RMS normalization."""

    return _reducescatter_residual_rmsnorm(
        input_tensor=input_tensor,
        residual=residual,
        weight=weight,
        rank=rank,
        group=group,
        eps=eps,
        max_token_num=max_token_num,
        use_oneshot=use_oneshot,
        trigger_completion_at_end=trigger_completion_at_end,
        fp32_acc=fp32_acc,
        block_quant_fp8=block_quant_fp8,
        add_in=add_in,
        launch_with_pdl=pdl_enabled(),
    )


def allgather_dual_rmsnorm(
    qkv: torch.Tensor,
    total_num_tokens: int,
    weight_q_a: torch.nn.Parameter,
    weight_kv_a: torch.nn.Parameter,
    rank: int,
    group: dist.ProcessGroup,
    eps_q: float,
    eps_kv: float,
    max_token_num: int,
    block_quant_fp8: bool = False,
    trigger_completion_at_end: bool = False,
    fp32_acc: bool = False,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run fused all-gather with dual RMS normalization."""

    return _allgather_dual_rmsnorm(
        qkv=qkv,
        total_num_tokens=total_num_tokens,
        weight_q_a=weight_q_a,
        weight_kv_a=weight_kv_a,
        rank=rank,
        group=group,
        eps_q=eps_q,
        eps_kv=eps_kv,
        max_token_num=max_token_num,
        block_quant_fp8=block_quant_fp8,
        trigger_completion_at_end=trigger_completion_at_end,
        fp32_acc=fp32_acc,
        launch_with_pdl=pdl_enabled(),
    )


__all__ = [
    "AllReduceFusionPattern",
    "AllReduceFusionWorkspace",
    "DeferredExpertRows",
    "allreduce_fusion",
    "allreduce_fusion_supported",
    "create_allreduce_fusion_workspace",
    "allgather_dual_rmsnorm",
    "allreduce_fusion_lane",
    "allreduce_lane_latent_norm",
    "allreduce_lane_latent_norm_supported",
    "allreduce_residual_rmsnorm",
    "moe_combine_allreduce_residual_rmsnorm",
    "allreduce_sandwich_rmsnorm",
    "prepare_allreduce_fusion",
    "prepare_quantized_allreduce_residual_rmsnorm",
    "quantized_allreduce_residual_rmsnorm",
    "quantized_allreduce_residual_rmsnorm_heap_bytes",
    "quantized_moe_combine_allreduce_residual_rmsnorm",
    "reducescatter_residual_rmsnorm",
]
