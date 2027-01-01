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

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
from tokenspeed_kernel.ops.gemm.types import RouterLogitPartials
from tokenspeed_kernel.ops.moe.types import RouterBiasSpace
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry, Priority
from tokenspeed_kernel.selection import (
    KernelPlan,
    NoKernelFoundError,
    override_candidates,
    resolve_kernel_override,
    select_kernel,
)
from tokenspeed_kernel.signature import (
    dense_format_signature,
    dense_tensor_format,
    format_signature,
)
from tokenspeed_kernel.traits import COMBINE_ORDERS

__all__ = [
    "try_router_gemm_nvfp4",
    "bf16_moe_routes",
    "relu2_moe_routes",
    "expert_norm_combine",
    "bf16_moe_routes_warmup",
    "gather_moe_routes",
    "moe_finalize_add_shared",
    "COMBINE_ORDERS",
    "RouterBiasSpace",
    "ExpertDispatch",
    "EplbDispatch",
    "MegaMoEStagingBuffers",
    "MaskedGateRouting",
    "dispatch_topk_ids",
    "record_expert_load",
    "validate_record_expert_load_inputs",
    "native_latent_moe_available",
    "latent_moe_decode_pipeline_available",
    "latent_moe_expert_shared",
    "latent_moe_input_projections",
    "try_latent_moe_input_projections",
    "try_latent_moe_route_projections",
    "MEGA_GATE_MIN_TOKENS",
    "mega_gate_warmup_token_counts",
    "moe_apply",
    "moe_plan",
    "moe_prepare_input_buffers",
    "moe_prepare_mega_moe_staging_buffers",
    "moe_process_weights",
    "moe_warmup",
    "moe_topk",
    "sigmoid_bias_topk_writes_output_buffers",
    "sigmoid_bias_topk_takes_logit_partials",
    "softmax_bias_topk",
    "plan_softmax_bias_topk",
    "torch_softmax_bias_topk",
    "packed_projection_weight_view",
    "moe_sigmoid_bias_topk_routing",
    "kimi3_sigmoid_bias_topk_sorted",
    "kimi3_sorted_routing_accepts",
    "kimi3_sorted_routing_fuses_shared_down",
    "kimi3_sorted_routing_scratch",
    "kimi3_sorted_routing_supported",
    "FUSED_ROUTING_MAX_TOKENS",
    "PreparedNvfp4Routing",
    "prepare_nvfp4_routing",
    "routed_input_scale_rmsnorm_sum",
    "routed_input_scale_rmsnorm_sum_gathered",
    "routed_sum_reduces_mailbox",
    "prepare_sm90_fp8_moe",
    "moe_sorted_down",
    "moe_sorted_gate_up",
    "prepare_moe_sorted_down_weight",
    "warmup_moe_sorted_prefill",
]


def try_router_gemm_nvfp4(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    quant_scale: torch.Tensor,
    *,
    override: str | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]] | None:
    """Try a fused router projection and NVFP4 input producer.

    Inputs are [tokens, hidden] activations, [experts, hidden] BF16 weights,
    and a scalar FP32 *quantization-domain* global scale (as used by the MoE
    consumer). Return BF16 logits and (packed E2M1 rows, linear E4M3 block
    scales), or None when automatic selection has no matching implementation.
    The caller retains routing and the unfused fallback. Explicit overrides
    must execute or raise; they are never silently ignored.
    """
    if hidden_states.ndim != 2 or router_weight.ndim != 2:
        raise ValueError("router projection requires 2D input and weights")
    if router_weight.shape[1] != hidden_states.shape[1]:
        raise ValueError("router weight width must match hidden states")
    if quant_scale.numel() != 1 or quant_scale.dtype != torch.float32:
        raise ValueError("router quantization scale must be a scalar FP32 tensor")
    if any(t.device != hidden_states.device for t in (router_weight, quant_scale)):
        raise ValueError("router inputs must be on the same device")
    traits = {
        "tokens": hidden_states.shape[0],
        "hidden_size": hidden_states.shape[1],
        "num_experts": router_weight.shape[0],
        "inputs_contiguous": all(
            t.is_contiguous() for t in (hidden_states, router_weight, quant_scale)
        ),
        "inputs_aligned_16": hidden_states.data_ptr() % 16
        == router_weight.data_ptr() % 16
        == 0,
        "pdl_enabled": pdl_enabled(),
    }
    override = resolve_kernel_override("moe", "router_gemm_nvfp4", override)
    try:
        kernel = select_kernel(
            "moe",
            "router_gemm_nvfp4",
            format_signature(
                hidden_states=dense_tensor_format(hidden_states.dtype),
                router_weight=dense_tensor_format(router_weight.dtype),
            ),
            traits=traits,
            override=override,
        )
    except NoKernelFoundError:
        if override is not None:
            raise
        return None
    ShapeCapture.get().record(
        "moe", "router_gemm_nvfp4", kernel.name, hidden_states.dtype, traits
    )
    with kernel_scope(
        "moe",
        "router_gemm_nvfp4",
        hidden_states.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        return kernel(hidden_states, router_weight, quant_scale)


def plan_softmax_bias_topk(
    *, dtype: torch.dtype, experts: int, top_k: int
) -> KernelPlan:
    """Plan FP32 softmax/bias routing with PyTorch's sorted top-k tie order.

    dtype describes logits; experts includes identity candidates. top_k and
    expert count are fixed model dimensions; token rows may vary at execution.
    The provider's batch-invariant domain is checked during selection.
    """
    if not 0 < top_k <= experts:
        raise ValueError("top_k must be in [1, experts]")
    return KernelPlan.select(
        "moe",
        "softmax_bias_topk",
        format_signature(router_logits=dense_tensor_format(dtype)),
        features=frozenset({"batch_invariant"}),
        static_traits={"experts": experts, "top_k": top_k, "tie_order": "torch"},
        variable_traits=frozenset({"m"}),
        declared_traits=frozenset({"tie_order"}),
        solution=None,
        ignore_layout=False,
    )


def softmax_bias_topk(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    *,
    top_k: int,
    num_real_experts: int,
    routed_scaling_factor: float,
    indices_dtype: torch.dtype,
    plan: KernelPlan,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute a planned torch-order router; return FP32 weights and expert IDs.

    router_logits is [tokens, candidates], correction_bias is [candidates].
    IDs >= num_real_experts become -1 without discarding their weights.
    Pass candidates as num_real_experts to keep all local IDs for group mapping.
    indices_dtype selects the returned integer dtype. The scale multiplies
    selected unbiased probabilities. No renormalization is performed here.
    """
    plan.validate(
        "moe",
        "softmax_bias_topk",
        format_signature(router_logits=dense_tensor_format(router_logits.dtype)),
        traits={
            "experts": router_logits.shape[-1],
            "top_k": top_k,
            "m": router_logits.shape[0],
            "tie_order": "torch",
        },
        features=frozenset({"batch_invariant"}),
        solution=None,
        override=None,
    )
    return plan.kernel(
        router_logits=router_logits,
        correction_bias=correction_bias,
        top_k=top_k,
        num_real_experts=num_real_experts,
        routed_scaling_factor=routed_scaling_factor,
        indices_dtype=indices_dtype,
    )


def prepare_sm90_fp8_moe(
    *,
    mode: Literal["default", "expected_m", "optimized"],
    max_num_stages_fc1: int = -1,
    max_num_stages_fc2: int = -1,
) -> Callable:
    """Prepare an explicit FlashInfer block-FP8 MoE implementation at init.

    Args:
        mode: ``default`` binds the installed FlashInfer implementation.
            ``expected_m`` binds the SM90 per-call load-hint backport.
            ``optimized`` adds tile-prefix and direct tile-to-expert lookup.
        max_num_stages_fc1: Optional FC1 grouped GEMM pipeline stage limit. ``-1`` keeps
            upstream selection; a positive integer of at least four caps the
            supported FC1 candidates. Requires a private mode.
        max_num_stages_fc2: Independent FC2 pipeline stage limit, with the
            same semantics and default as ``max_num_stages_fc1``.

    Returns:
        A callable accepting FlashInfer's ``cutlass_fused_moe`` arguments and
        returning its output list. Private modes additionally accept a positive
        uint32 ``expected_m`` or None. Callers compute that hint from their own
        routing layout. Initialize before warmup and CUDA graph capture;
        private modes require FlashInfer 0.7.8, Hopper, and a working JIT compiler.
    """
    from tokenspeed_kernel.thirdparty.flashinfer.sm90_moe import make_cutlass_fused_moe

    return make_cutlass_fused_moe(
        mode=mode,
        max_num_stages_fc1=max_num_stages_fc1,
        max_num_stages_fc2=max_num_stages_fc2,
    )


# ===-----------------------------------------------------------------------===#
# Expert placement dispatch
# ===-----------------------------------------------------------------------===#


# Expert placement dispatch: logical top-k ids onto physical replicas.
#
# With redundant experts a logical expert has several physical replicas, each
# on some rank. Routing then emits physical ids: every rank runs the same
# routing over the same tokens, so the replica must be a pure function of the
# token row and route rank -- ``replicas[logical, (row + rank) % count]`` --
# for exactly one rank to own each (token, expert) pair. ``dispatch_topk_ids``
# is the production implementation of that choice, in tensor ops (two gathers
# and a modulo over ``[tokens, top_k]``); a fused Triton kernel is a
# follow-up, see ``README.md``. Load counting is the runtime's
# (``record_expert_load``), applied to the mapped ids after routing.


@dataclass(frozen=True)
class ExpertDispatch:
    """One MoE layer's logical-to-physical routing tables.

    Attributes:
        replicas: ``[num_logical, X]`` int32 physical ids of every logical
            expert's replicas, ``-1`` padded; contiguous.
        num_replicas: ``[num_logical]`` int32 valid entries per row, all >= 1.
    """

    replicas: torch.Tensor
    num_replicas: torch.Tensor

    def __post_init__(self) -> None:
        if self.replicas.ndim != 2 or self.replicas.dtype != torch.int32:
            raise ValueError("replicas must be an int32 [num_logical, X] table")
        if (
            self.num_replicas.shape != (self.replicas.shape[0],)
            or self.num_replicas.dtype != torch.int32
        ):
            raise ValueError("num_replicas must be int32 [num_logical]")
        if not (self.replicas.is_contiguous() and self.num_replicas.is_contiguous()):
            raise ValueError("dispatch tables must be contiguous")

    @property
    def max_replicas(self) -> int:
        return self.replicas.shape[1]


@dataclass(frozen=True)
class MaskedGateRouting:
    """Live token rows for fused sqrt-softplus routing, with optional replica mapping.

    A nonnegative random_rank selects native random routes for live rows.
    With random_rank=None the router uses checkpoint scores. Both paths write
    -1 IDs and zero weights for masked rows before dispatch.
    """

    valid_rows: torch.Tensor
    random_rank: int | None
    dispatch: ExpertDispatch | None


@dataclass(frozen=True)
class EplbDispatch(ExpertDispatch):
    """Rank-local replica tables and counters for online MegaMoE routing.

    physical_load holds one int64 count per physical slot. recording_enabled
    is a device boolean for a short sampling window, or None to count every
    forward. The caller supplies the live-row mask for each batch.
    source_rank is the EP rank staging these rows; it offsets the replica
    choice so ranks with the same local rows use different replicas.
    """

    physical_load: torch.Tensor
    recording_enabled: torch.Tensor | None
    source_rank: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.physical_load.ndim != 1
            or self.physical_load.dtype != torch.int64
            or not self.physical_load.is_contiguous()
            or self.physical_load.device != self.replicas.device
            or self.num_replicas.device != self.replicas.device
        ):
            raise ValueError(
                "EPLB needs contiguous int64 slot counters on the replica tables' device"
            )
        if self.recording_enabled is not None and (
            self.recording_enabled.numel() != 1
            or self.recording_enabled.dtype != torch.bool
            or self.recording_enabled.device != self.physical_load.device
        ):
            raise ValueError("EPLB recording_enabled must be a device boolean scalar")


def dispatch_topk_ids(topk_ids: torch.Tensor, dispatch: ExpertDispatch) -> torch.Tensor:
    """Map logical top-k ids onto physical replicas (the serving path).

    Replica ``(row + route rank) % count`` of each logical expert, so every
    rank running the same routing over the same rows picks the same replica
    and the replicas of a hot expert share its routes evenly. Tensor ops,
    graph-capturable; the ids must all be real experts in ``[0, num_logical)``
    (the runtime masks zero experts and padding around this call).

    Args:
        topk_ids: ``[tokens, top_k]`` logical ids, every entry in
            ``[0, num_logical)``.
        dispatch: The layer's replica tables.

    Returns:
        ``[tokens, top_k]`` physical ids in ``topk_ids``' dtype.
    """
    rows = torch.arange(topk_ids.shape[0], device=topk_ids.device)[:, None]
    ranks = torch.arange(topk_ids.shape[1], device=topk_ids.device)[None, :]
    logical = topk_ids.long()
    count = dispatch.num_replicas.long()[logical]
    physical = dispatch.replicas.long()[logical, (rows + ranks) % count]
    return physical.to(topk_ids.dtype)


def validate_record_expert_load_inputs(
    topk_ids: torch.Tensor,
    live_rows: torch.Tensor,
    physical_load: torch.Tensor,
    recording_enabled: torch.Tensor | None,
) -> tuple[int, int, int]:
    """Validate shapes, dtypes, and devices for ``record_expert_load``.

    Args:
        topk_ids: Physical expert IDs shaped ``[rows, top_k]`` (int32 or
            int64).
        live_rows: 1D boolean row mask covering at least ``rows`` elements.
        physical_load: 1D int32 or int64 per-expert counter buffer with at
            least one slot.
        recording_enabled: Optional 1-element boolean device flag gating
            updates.

    Returns:
        Tuple ``(rows, top_k, num_physical_experts)`` giving the row count,
        top-k width, and physical-expert count.
    """
    if topk_ids.ndim != 2:
        raise ValueError("topk_ids must be 2D [rows, top_k]")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must have dtype int32 or int64")
    rows, top_k = topk_ids.shape
    if (
        live_rows.ndim != 1
        or live_rows.dtype != torch.bool
        or live_rows.shape[0] < rows
    ):
        raise ValueError(
            f"live_rows must be 1D bool with length >= {rows}, got "
            f"{tuple(live_rows.shape)}"
        )
    if physical_load.ndim != 1 or physical_load.dtype not in (torch.int32, torch.int64):
        raise ValueError("physical_load must be a 1D int32 or int64 tensor")
    num_physical_experts = physical_load.shape[0]
    if num_physical_experts <= 0:
        raise ValueError("physical_load must have at least one expert slot")
    device = topk_ids.device
    if live_rows.device != device or physical_load.device != device:
        raise ValueError("topk_ids, live_rows, and physical_load must share one device")
    if recording_enabled is not None and (
        recording_enabled.numel() != 1
        or recording_enabled.dtype != torch.bool
        or recording_enabled.device != device
    ):
        raise ValueError(
            "recording_enabled must be a 1-element bool tensor on the same device"
        )
    return rows, top_k, num_physical_experts


def _record_expert_load_cpu(
    topk_ids: torch.Tensor,
    live_rows: torch.Tensor,
    physical_load: torch.Tensor,
    recording_enabled: torch.Tensor | None,
    rows: int,
    top_k: int,
    num_physical_experts: int,
) -> None:
    if rows == 0 or top_k == 0:
        return
    if recording_enabled is not None and not bool(recording_enabled.item()):
        return
    valid = (topk_ids >= 0) & live_rows[:rows].unsqueeze(1)
    if bool((valid & (topk_ids >= num_physical_experts)).any().item()):
        raise ValueError("physical expert id out of range")
    physical_load.scatter_add_(
        0,
        topk_ids.masked_fill(~valid, 0).reshape(-1).long(),
        valid.reshape(-1).to(physical_load.dtype),
    )


def record_expert_load(
    topk_ids: torch.Tensor,
    live_rows: torch.Tensor,
    physical_load: torch.Tensor,
    *,
    recording_enabled: torch.Tensor | None = None,
    override: str | None,
    solution: str | None,
) -> None:
    """Count non-negative physical expert routes on live rows in place.

    Args:
        topk_ids: Physical expert ids shaped ``[rows, top_k]`` (int32 or int64).
        live_rows: Boolean row mask covering at least ``rows`` elements.
        physical_load: 1D int32 or int64 counters incremented in place.
        recording_enabled: Optional 1-element bool device flag gating updates.
        override: Registered kernel override name, or ``None`` for automatic
            selection.
        solution: Registered solution filter, or ``None`` for automatic
            selection.
    """
    rows, top_k, num_physical_experts = validate_record_expert_load_inputs(
        topk_ids, live_rows, physical_load, recording_enabled
    )
    if topk_ids.device.type == "cpu":
        if override is not None or solution is not None:
            raise ValueError("override and solution are only supported on GPU tensors")
        _record_expert_load_cpu(
            topk_ids,
            live_rows,
            physical_load,
            recording_enabled,
            rows,
            top_k,
            num_physical_experts,
        )
        return
    kernel = select_kernel(
        "moe",
        "record_expert_load",
        dense_format_signature(("topk_ids",), (topk_ids.dtype,)),
        override=override,
        solution=solution,
    )
    kernel(topk_ids, live_rows, physical_load, recording_enabled)


# How a token's routed-expert contributions are combined across the MoE
# TP-EP group (``moe_plan(combine_order=...)``):
#
# ``"rank"``
#     The apply kernel returns this rank's partial (its experts, or its K-split
#     of the down projection); the caller sums the partials rank by rank with
#     its all-reduce / reduce-scatter and adds anything else (an identity
#     zero-expert residual) around that reduction. Every registered kernel
#     serves this form; declaring the trait is optional.
# ``"slot"``
#     The apply kernel exchanges the per-route outputs across the EP group
#     itself (``plan["process_group"]``) and folds each token's top-k slots in
#     fp32 in slot order, zero-expert residual included, returning the
#     complete routed output: the caller must not reduce it again and must
#     hand the kernel the raw top-k (zero-expert ids intact, weights kept).
#     Only kernels declaring ``combine_order={"slot", ...}`` are eligible.

# ===-----------------------------------------------------------------------===#
# Latent-MoE input projections
# ===-----------------------------------------------------------------------===#


# Column tiles of a packed projection GEMM must not straddle a projection
# boundary, so every projection width has to be a multiple of the tile width.
REGION_ALIGNMENT = 128


def packed_projection_weight_view(
    router_weight: torch.Tensor,
    routed_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Return the single tensor backing consecutive projection weights.

    Returns ``None`` unless the weights are contiguous rows of one allocation
    in router/routed/shared order (router/routed without the shared weight),
    which is what lets one GEMM read them as a single operand.
    """
    parts = (router_weight, routed_weight)
    if shared_gate_up_weight is not None:
        parts += (shared_gate_up_weight,)
    if not all(part.ndim == 2 and part.is_contiguous() for part in parts):
        return None
    hidden_size = router_weight.shape[1]
    if any(part.shape[1] != hidden_size for part in parts):
        return None
    # Adjacent addresses alone are not enough: separate allocations can land
    # back to back, and reading across them would run off the end of the first.
    storage = router_weight.untyped_storage()
    if any(part.untyped_storage().data_ptr() != storage.data_ptr() for part in parts):
        return None
    row_bytes = hidden_size * router_weight.element_size()
    address = router_weight.data_ptr()
    for part in parts:
        if part.data_ptr() != address:
            return None
        address += part.shape[0] * row_bytes
    if address > storage.data_ptr() + storage.nbytes():
        return None
    total_rows = sum(part.shape[0] for part in parts)
    return router_weight.as_strided((total_rows, hidden_size), (hidden_size, 1))


def _weights_packed(weights: tuple[torch.Tensor, ...]) -> bool:
    """Return whether one GEMM can read the three weights as a single operand.

    Beyond sharing an allocation, every projection width must be a multiple of
    the column-tile width so that no tile straddles two projections and the
    epilogue stays uniform across a program.
    """
    if packed_projection_weight_view(*weights) is None:
        return False
    return all(weight.shape[0] % REGION_ALIGNMENT == 0 for weight in weights)


def latent_moe_input_projections(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    routed_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor,
    *,
    gate_clamp: float,
    up_clamp: float | None = None,
    override: str | None = None,
    solution: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the three independent consumers of a latent-MoE input.

    The operation computes FP32 router logits, a materialized routed latent,
    and a materialized gated shared-expert input. A backend may fuse the three
    independent projections; unsupported shapes execute the same composition
    with PyTorch.

    Args:
        hidden_states: Input shaped ``[tokens, hidden_size]``.
        router_weight: Router weight shaped ``[experts, hidden_size]``.
        routed_weight: Latent projection shaped ``[latent_size, hidden_size]``.
        shared_gate_up_weight: Stacked shared gate/up projection shaped
            ``[2 * shared_size, hidden_size]``.
        gate_clamp: Positive tanh clamp for the shared gate branch.
        up_clamp: Optional positive tanh clamp for the shared up branch.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        ``(router_logits, routed_input, shared_input)``.
    """
    result = try_latent_moe_input_projections(
        hidden_states,
        router_weight,
        routed_weight,
        shared_gate_up_weight,
        gate_clamp=gate_clamp,
        up_clamp=up_clamp,
        override=override,
        solution=solution,
    )
    if result is not None:
        return result

    router_logits = torch.nn.functional.linear(
        hidden_states.float(), router_weight.float()
    )
    routed_input = torch.nn.functional.linear(hidden_states, routed_weight)
    shared_raw = torch.nn.functional.linear(hidden_states, shared_gate_up_weight)
    gate, up = shared_raw.chunk(2, dim=-1)
    gate_fp32 = gate.float()
    up_fp32 = up.float()
    gate_fp32 = gate_clamp * torch.tanh(gate_fp32 / gate_clamp)
    gate_fp32 *= torch.sigmoid(gate.float())
    if up_clamp is not None:
        up_fp32 = up_clamp * torch.tanh(up_fp32 / up_clamp)
    shared_input = (gate_fp32 * up_fp32).to(hidden_states.dtype)
    return router_logits, routed_input, shared_input


def try_latent_moe_input_projections(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    routed_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor,
    *,
    gate_clamp: float,
    up_clamp: float | None,
    override: str | None = None,
    solution: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run a fused input projection, or return None without projecting.

    Arguments and outputs match :func:`latent_moe_input_projections`. A caller
    that schedules separate projections can retain that scheduling when no
    fused implementation supports the inputs. Automatic selection declines
    correctness references; explicit backend requests are preserved.
    """
    if hidden_states.ndim != 2 or hidden_states.shape[0] < 1:
        raise ValueError("hidden_states must have shape [tokens, hidden_size]")
    tokens, hidden_size = hidden_states.shape
    weights = (router_weight, routed_weight, shared_gate_up_weight)
    if any(
        weight.ndim != 2
        or weight.shape[1] != hidden_size
        or weight.dtype != hidden_states.dtype
        or weight.device != hidden_states.device
        for weight in weights
    ):
        raise ValueError(
            "projection weights must match the input width, dtype, and device"
        )
    if shared_gate_up_weight.shape[0] % 2:
        raise ValueError("shared gate/up output width must be even")
    if gate_clamp <= 0.0 or (up_clamp is not None and up_clamp <= 0.0):
        raise ValueError("activation clamp values must be positive")

    signature = format_signature(
        hidden_states=dense_tensor_format(hidden_states.dtype),
        router_weight=dense_tensor_format(router_weight.dtype),
        routed_weight=dense_tensor_format(routed_weight.dtype),
        shared_gate_up_weight=dense_tensor_format(shared_gate_up_weight.dtype),
    )
    traits = {
        "tokens": tokens,
        "hidden_size": hidden_size,
        "num_experts": router_weight.shape[0],
        "latent_size": routed_weight.shape[0],
        "shared_size": shared_gate_up_weight.shape[0] // 2,
        "inputs_contiguous": all(
            tensor.is_contiguous() for tensor in (hidden_states, *weights)
        ),
        "weights_packed": _weights_packed(weights),
        "hidden_size_multiple_64": hidden_size % 64 == 0,
        "gate_clamp": gate_clamp,
        "up_clamp": up_clamp,
    }
    override = resolve_kernel_override("moe", "latent_input", override)
    try:
        kernel = select_kernel(
            "moe",
            "latent_input",
            signature,
            traits=traits,
            override=override,
            solution=solution,
        )
    except NoKernelFoundError:
        if override is not None or solution is not None:
            raise
        kernel = None

    if kernel is not None and override is None and solution is None:
        spec = KernelRegistry.get().get_by_name(kernel.name)
        assert spec is not None
        if spec.priority == Priority.REFERENCE:
            return None

    if kernel is not None:
        ShapeCapture.get().record(
            "moe",
            "latent_input",
            kernel.name,
            hidden_states.dtype,
            traits,
        )
        with kernel_scope(
            "moe",
            "latent_input",
            hidden_states.dtype,
            kernel_name=kernel.name,
            **traits,
        ):
            return kernel(
                hidden_states=hidden_states,
                router_weight=router_weight,
                routed_weight=routed_weight,
                shared_gate_up_weight=shared_gate_up_weight,
                gate_clamp=gate_clamp,
                up_clamp=up_clamp,
            )

    return None


def try_latent_moe_route_projections(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    routed_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Project the router logits and routed latent in one pass, or return None.

    For callers whose shared experts read other rows than the router, so the
    shared gate/up cannot join the packed GEMM (attention DP with TP). The two
    weights must be consecutive rows of one allocation
    (:func:`packed_projection_weight_view`). Automatic selection declines
    correctness references, so a caller keeps its separate projections where
    no kernel serves.

    Args:
        hidden_states: ``[tokens, hidden_size]`` activation, at least one row.
        router_weight: ``[num_experts, hidden_size]`` router weight.
        routed_weight: ``[latent_size, hidden_size]`` routed down-projection
            weight, the rows right after ``router_weight``.

    Returns:
        ``(router_logits, routed_input)``: contiguous FP32 ``[tokens,
        num_experts]`` logits and the contiguous ``[tokens, latent_size]``
        latent in the input dtype, or None.
    """
    if hidden_states.ndim != 2 or hidden_states.shape[0] < 1:
        raise ValueError("hidden_states must have shape [tokens, hidden_size]")
    tokens, hidden_size = hidden_states.shape
    weights = (router_weight, routed_weight)
    if any(
        weight.ndim != 2
        or weight.shape[1] != hidden_size
        or weight.dtype != hidden_states.dtype
        or weight.device != hidden_states.device
        for weight in weights
    ):
        raise ValueError(
            "projection weights must match the input width, dtype, and device"
        )
    signature = format_signature(
        hidden_states=dense_tensor_format(hidden_states.dtype),
        router_weight=dense_tensor_format(router_weight.dtype),
        routed_weight=dense_tensor_format(routed_weight.dtype),
    )
    traits = {
        "tokens": tokens,
        "hidden_size": hidden_size,
        "num_experts": router_weight.shape[0],
        "latent_size": routed_weight.shape[0],
        "inputs_contiguous": hidden_states.is_contiguous(),
        "weights_packed": packed_projection_weight_view(*weights) is not None,
    }
    try:
        kernel = select_kernel("moe", "latent_route_input", signature, traits=traits)
    except NoKernelFoundError:
        return None
    spec = KernelRegistry.get().get_by_name(kernel.name)
    assert spec is not None
    if spec.priority == Priority.REFERENCE:
        return None
    ShapeCapture.get().record(
        "moe", "latent_route_input", kernel.name, hidden_states.dtype, traits
    )
    with kernel_scope(
        "moe",
        "latent_route_input",
        hidden_states.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        return kernel(
            hidden_states=hidden_states,
            router_weight=router_weight,
            routed_weight=routed_weight,
        )


# ===-----------------------------------------------------------------------===#
# Latent-MoE joint routed/shared decode
# ===-----------------------------------------------------------------------===#


class _UnsetLinearClamp:
    pass


_UNSET_LINEAR_CLAMP = _UnsetLinearClamp()


def _selection(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_input: torch.Tensor,
    shared_weight: torch.Tensor,
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
):
    signature = format_signature(
        hidden_states=dense_tensor_format(hidden_states.dtype),
        w13_weight=dense_tensor_format(w13_weight.dtype),
        w13_scale=dense_tensor_format(w13_scale.dtype),
        w2_weight=dense_tensor_format(w2_weight.dtype),
        w2_scale=dense_tensor_format(w2_scale.dtype),
        topk_weights=dense_tensor_format(topk_weights.dtype),
        topk_ids=dense_tensor_format(topk_ids.dtype),
        shared_input=dense_tensor_format(shared_input.dtype),
        shared_weight=dense_tensor_format(shared_weight.dtype),
        routed_out=dense_tensor_format(routed_out.dtype),
        shared_out=dense_tensor_format(shared_out.dtype),
    )
    traits = {
        "tokens": hidden_states.shape[0],
        "latent_size": hidden_states.shape[1],
        "topk": topk_ids.shape[1],
        "num_local_experts": w13_weight.shape[0],
        "intermediate_size": (
            w13_weight.shape[1] * 8
            if len(w13_weight.shape) == 6
            else w2_weight.shape[-1] * 2
        ),
        "shared_size": shared_input.shape[1],
        "output_size": shared_weight.shape[0],
        "linear_weights": len(w13_weight.shape) != 6,
        "inputs_contiguous": all(
            tensor.is_contiguous()
            for tensor in (
                hidden_states,
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
                topk_weights,
                topk_ids,
                shared_input,
                shared_weight,
                routed_out,
                shared_out,
            )
        ),
    }
    return signature, traits


def latent_moe_decode_pipeline_available(
    router_weight: torch.Tensor,
    routed_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    expert_plan: Mapping[str, Any],
    *,
    topk: int,
    linear_clamp: float | None | _UnsetLinearClamp = _UNSET_LINEAR_CLAMP,
) -> bool:
    """Return whether joint routed/shared small-batch decode is available.

    This construction-time probe owns backend, tensor-format, expert-plan, and
    exact-shape constraints needed by the orchestration-level optimization. An
    A8 input-policy plan can share its N16 bank with this A16 decoder. Explicit
    FP8 plans cannot use the decoder. An A8 plan must provide ``linear_clamp``
    explicitly; callers of the pre-existing A16 probe may omit it.
    """
    projection_weights = (
        router_weight,
        routed_weight,
        shared_gate_up_weight,
        shared_down_weight,
    )
    expert_tensors = (w13_weight, w13_scale, w2_weight, w2_scale)
    apply_kernel_name = expert_plan.get("apply_kernel_name")
    is_a8 = apply_kernel_name == "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply"
    # Construction precedes preprocessing. The selected plan promises N16
    # cells; execution validates their physical axes, not transient attributes.
    uses_n16_weights = (
        is_a8
        and linear_clamp is not _UNSET_LINEAR_CLAMP
        and linear_clamp is not None
        and expert_plan.get("internal_activation_dtype") != "fp8"
    )
    uses_linear_weights = (
        apply_kernel_name == "gluon_mxfp4_a16w4_situ_ep_precomputed_moe_apply"
        or (
            is_a8
            and linear_clamp is None
            and expert_plan.get("internal_activation_dtype") != "fp8"
        )
    ) and all(len(t.shape) == 3 for t in expert_tensors)
    if not (
        (uses_linear_weights or uses_n16_weights)
        and router_weight.dtype
        == routed_weight.dtype
        == shared_gate_up_weight.dtype
        == shared_down_weight.dtype
        == torch.bfloat16
        and shared_gate_up_weight.shape[0] % 2 == 0
        and all(
            tensor.is_cuda and tensor.is_contiguous()
            for tensor in (*projection_weights, *expert_tensors)
        )
    ):
        return False

    traits = {
        "tokens": 1,
        "latent_size": routed_weight.shape[0],
        "topk": topk,
        "num_local_experts": w13_weight.shape[0],
        "intermediate_size": (
            w13_weight.shape[1] * 8
            if len(w13_weight.shape) == 6
            else w2_weight.shape[-1] * 2
        ),
        "shared_size": shared_gate_up_weight.shape[0] // 2,
        "output_size": shared_down_weight.shape[0],
        "linear_weights": uses_linear_weights,
        "inputs_contiguous": True,
    }
    for tokens in range(1, 5):
        traits["tokens"] = tokens
        for topk_weight_dtype in (torch.bfloat16, torch.float32):
            signature = format_signature(
                hidden_states=dense_tensor_format(routed_weight.dtype),
                w13_weight=dense_tensor_format(w13_weight.dtype),
                w13_scale=dense_tensor_format(w13_scale.dtype),
                w2_weight=dense_tensor_format(w2_weight.dtype),
                w2_scale=dense_tensor_format(w2_scale.dtype),
                topk_weights=dense_tensor_format(topk_weight_dtype),
                topk_ids=dense_tensor_format(torch.int32),
                shared_input=dense_tensor_format(shared_gate_up_weight.dtype),
                shared_weight=dense_tensor_format(shared_down_weight.dtype),
                routed_out=dense_tensor_format(routed_weight.dtype),
                shared_out=dense_tensor_format(shared_down_weight.dtype),
            )
            try:
                select_kernel("moe", "latent_expert_shared", signature, traits=traits)
            except NoKernelFoundError:
                continue
            break
        else:
            return False
    return True


def latent_moe_expert_shared(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_input: torch.Tensor,
    shared_weight: torch.Tensor,
    *,
    activation_clamp: float,
    linear_clamp: float | None,
    expert_start: int,
    w13_interleaved: bool,
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
    override: str | None = None,
    solution: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run routed experts and an independent shared down-projection jointly.

    This operation is optional and has no opaque fallback: callers use
    :func:`latent_moe_decode_pipeline_available` before choosing the joint
    orchestration. Ordinary model execution remains the fallback.
    """
    signature, traits = _selection(
        hidden_states,
        w13_weight,
        w13_scale,
        w2_weight,
        w2_scale,
        topk_weights,
        topk_ids,
        shared_input,
        shared_weight,
        routed_out,
        shared_out,
    )
    kernel = select_kernel(
        "moe",
        "latent_expert_shared",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    result = kernel(
        hidden_states=hidden_states,
        w13_weight=w13_weight,
        w13_scale=w13_scale,
        w2_weight=w2_weight,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_input=shared_input,
        shared_weight=shared_weight,
        activation_clamp=activation_clamp,
        linear_clamp=linear_clamp,
        expert_start=expert_start,
        w13_interleaved=w13_interleaved,
        routed_out=routed_out,
        shared_out=shared_out,
    )
    if not isinstance(result, tuple):
        raise RuntimeError("joint latent MoE kernel did not return both outputs")
    return result


def native_latent_moe_available() -> bool:
    """Return whether the active backend provides native latent-space MoE."""

    return current_platform().is_amd


# ===-----------------------------------------------------------------------===#
# Routing: softmax top-k
# ===-----------------------------------------------------------------------===#


_TRITON_MAX_EXPERTS = 1024
_TRITON_MAX_TOPK = 32
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _triton_eligible(router_logits: torch.Tensor, topk: int) -> bool:
    return (
        router_logits.is_cuda
        and router_logits.dtype in _SUPPORTED_DTYPES
        and router_logits.shape[0] > 0
        and router_logits.stride(1) == 1
        and router_logits.shape[1] <= _TRITON_MAX_EXPERTS
        and topk <= _TRITON_MAX_TOPK
    )


def _moe_softmax_topk(
    router_logits: torch.Tensor,
    topk: int,
    *,
    topk_indices_dtype: torch.dtype,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    override: str | None = None,
    solution: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select experts using softmax routing in one fused launch when supported.

    Args:
        router_logits: Router logits shaped ``[tokens, experts]``. Inputs
            matching a registered Triton implementation use it; others use
            the PyTorch fallback.
        topk: Number of experts selected per token.
        topk_indices_dtype: Integer dtype for returned expert ids.
        renormalize: Normalize the selected weights to sum to one. When false,
            return probabilities from the softmax over all experts.
        routed_scaling_factor: Scale applied to every selected route weight.
        override: Optional exact registered kernel name.
        solution: Optional implementation solution, such as ``"triton"`` or
            ``"torch"``.

    Returns:
        ``(topk_weights, topk_ids)`` shaped ``[tokens, topk]``. Weights are
        FP32 and ids use ``topk_indices_dtype``.
    """
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape [tokens, experts]")
    tokens, experts = router_logits.shape
    if not router_logits.is_floating_point():
        raise ValueError("router_logits must have a floating-point dtype")
    if not 0 < topk <= experts:
        raise ValueError(f"topk must be in [1, {experts}], got {topk}")
    if topk_indices_dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_indices_dtype must be torch.int32 or torch.int64")
    if tokens == 0:
        shape = (0, topk)
        return (
            torch.empty(shape, device=router_logits.device, dtype=torch.float32),
            torch.empty(
                shape,
                device=router_logits.device,
                dtype=topk_indices_dtype,
            ),
        )

    if (
        override is None
        and solution is None
        and not _triton_eligible(router_logits, topk)
    ):
        solution = "torch"
    enable_pdl = pdl_enabled()
    if override is None and solution == "torch":
        return torch_softmax_topk(
            router_logits=router_logits,
            topk=topk,
            topk_indices_dtype=topk_indices_dtype,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            enable_pdl=enable_pdl,
        )

    kernel = select_kernel(
        "moe",
        "softmax_topk",
        format_signature(
            router_logits=dense_tensor_format(router_logits.dtype),
        ),
        traits={"tokens": int(tokens), "experts": int(experts), "topk": int(topk)},
        override=override,
        solution=solution,
    )
    return kernel(
        router_logits=router_logits,
        topk=topk,
        topk_indices_dtype=topk_indices_dtype,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        enable_pdl=enable_pdl,
    )


# ===-----------------------------------------------------------------------===#
# Routing: sigmoid-bias top-k
# ===-----------------------------------------------------------------------===#


def _gluon_eligible(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
) -> bool:
    tokens, experts = router_logits.shape
    return (
        router_logits.is_cuda
        and router_logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and tokens > 0
        and 0 < topk <= 16
        and topk <= experts <= 1024
        and router_logits.stride(1) == 1
        and correction_bias.is_contiguous()
    )


def sigmoid_bias_topk_takes_logit_partials() -> bool:
    """Whether biased sigmoid top-k may be handed ``RouterLogitPartials``.

    A configured ``moe.sigmoid_bias_topk`` override, a kernel or a solution
    name, pins what the selection resolves to; only kernels declaring
    ``logit_partials`` read them, so callers otherwise project the logits whole.

    Returns:
        False when the override resolves to no kernel declaring ``logit_partials``.
    """
    name = resolve_kernel_override("moe", "sigmoid_bias_topk", None)
    if name is None:
        return True
    return any(
        "logit_partials" in spec.features
        for spec in override_candidates(
            KernelRegistry.get(), "moe", "sigmoid_bias_topk", name
        )
    )


def _moe_sigmoid_bias_topk(
    router_logits: torch.Tensor | RouterLogitPartials,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    bias_space: Literal["logit", "score"],
    routed_scaling_factor: float = 1.0,
    normalize_topk_weights: bool = True,
    logical_to_physical_map: torch.Tensor | None = None,
    weights_dtype: torch.dtype = torch.float32,
    override: str | None = None,
    solution: str | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    num_token_non_padded: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select experts using ``sigmoid(logits) + bias`` or ``logits + bias``.

    Args:
        router_logits: Router logits with shape ``[tokens, experts]``, or
            ``RouterLogitPartials`` for a kernel declaring ``logit_partials``
            to add in slice order; partials take no ``logical_to_physical_map``.
        correction_bias: Expert-selection bias with shape ``[experts]``.
        topk: Number of experts selected per token.
        routed_scaling_factor: Scale applied after optional normalization.
        normalize_topk_weights: Normalize selected sigmoid scores when true.
        logical_to_physical_map: Optional ``[experts]`` integer map applying
            static expert-location dispatch to the selected ids (fused into
            the specialized decode kernel; a gather elsewhere).
        weights_dtype: Dtype for allocated route weights (expert selection
            always runs in FP32), and the precision that selects the kernel
            automatically. Supplied output buffers select their own storage
            precision, and the kernel when ``override`` or ``solution`` pins it.
        override: Optional exact registered kernel name.
        solution: Optional implementation solution.
        out: Optional contiguous weight and expert-ID output buffers. FP32
            weight storage retains FP32 precision, including when
            ``weights_dtype`` is BF16. IDs can use INT32 or INT64. The selected
            kernel must support these buffers.
        num_token_non_padded: Optional [1] INT32 device count of leading rows
            to route; later rows (a padded graph's filler) get ids -1 and
            weights 0. A kernel declaring the ``num_token_non_padded``
            feature is preferred, and must also apply any dispatch map; where
            none serves the call, the unpadded route runs and the padded rows
            are masked after it.
        bias_space: Whether ``correction_bias`` is added in ``"score"`` space
            (``sigmoid(logits) + bias``) or ``"logit"`` space
            (``logits + bias``). Weights are always unbiased sigmoid scores.

    Returns:
        ``(topk_weights, topk_ids)`` with shapes ``[tokens, topk]``. Supplied
        output buffers are returned in place. Without buffers, weights use
        ``weights_dtype`` and IDs use INT32. A dispatch map produces physical IDs.
    """
    if bias_space not in ("logit", "score"):
        raise ValueError(f"bias_space must be 'logit' or 'score', got {bias_space!r}")
    partials = router_logits if isinstance(router_logits, RouterLogitPartials) else None
    if partials is not None:
        if logical_to_physical_map is not None:
            raise ValueError("router logit partials take no expert-id map")
        # The first slice stands in for the logits' shape, device and layout.
        router_logits = partials.partials[0]
    if router_logits.dim() != 2:
        raise ValueError("router_logits must have shape [tokens, experts]")
    tokens, experts = router_logits.shape
    if correction_bias.shape != (experts,):
        raise ValueError("correction_bias must have shape [experts]")
    if correction_bias.device != router_logits.device:
        raise ValueError("correction_bias and router_logits must share a device")
    if logical_to_physical_map is not None and (
        logical_to_physical_map.shape != (experts,)
        or logical_to_physical_map.dtype not in (torch.int32, torch.int64)
        or logical_to_physical_map.device != router_logits.device
        or not logical_to_physical_map.is_contiguous()
    ):
        raise ValueError(
            "logical_to_physical_map must be contiguous colocated INT32/INT64 "
            "[experts]"
        )
    if not 0 < topk <= experts:
        raise ValueError(f"topk must be in [1, {experts}], got {topk}")
    if out is not None:
        weights, ids = out
        shape = (tokens, topk)
        for tensor in out:
            if (
                tensor.shape != shape
                or tensor.device != router_logits.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"Routing output must be contiguous {shape} on {router_logits.device}"
                )
        if weights.dtype != weights_dtype and not (
            weights_dtype == torch.bfloat16 and weights.dtype == torch.float32
        ):
            raise ValueError(
                "Routing weights must use the requested dtype or FP32 storage "
                "for BF16 requests"
            )
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Routing expert IDs must use INT32 or INT64")
    if tokens == 0:
        if out is not None:
            return out
        return (
            torch.empty((0, topk), dtype=weights_dtype, device=router_logits.device),
            torch.empty((0, topk), dtype=torch.int32, device=router_logits.device),
        )
    choice = _choose_sigmoid_bias_topk(
        router_logits,
        correction_bias,
        topk,
        partials=partials is not None,
        bias_space=bias_space,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        logical_to_physical_map=logical_to_physical_map,
        weights_dtype=weights_dtype,
        storage_dtype=weights_dtype if out is None else out[0].dtype,
        ids_dtype=torch.int32 if out is None else out[1].dtype,
        override=override,
        solution=solution,
        bounded=num_token_non_padded is not None,
    )
    if out is not None and not choice.takes_buffers:
        raise ValueError(f"{choice.kernel.name} does not accept routing output buffers")
    if (
        num_token_non_padded is not None
        and logical_to_physical_map is not None
        and not choice.mapped
    ):
        raise ValueError("bounded routes need a kernel that maps expert ids itself")
    kwargs = dict(
        router_logits=router_logits if partials is None else partials,
        correction_bias=correction_bias,
        topk=topk,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        weights_dtype=weights_dtype,
    )
    if choice.mapped:
        kwargs["logical_to_physical_map"] = logical_to_physical_map
    if choice.bounded:
        kwargs["num_token_non_padded"] = num_token_non_padded
    if choice.spec is not None and "logit_bias_space" in choice.spec.features:
        kwargs["bias_space"] = bias_space
    if choice.takes_buffers:
        topk_weights, topk_ids = choice.kernel(**kwargs, out=out)
    else:
        topk_weights, topk_ids = choice.kernel(**kwargs)
    if choice.mapped:
        return topk_weights, topk_ids
    if num_token_non_padded is not None and not choice.bounded:
        rows = torch.arange(topk_ids.shape[0], device=topk_ids.device)
        padded = (rows >= num_token_non_padded).unsqueeze(1)
        topk_ids.masked_fill_(padded, -1)
        topk_weights.masked_fill_(padded, 0)
    if logical_to_physical_map is not None:
        topk_ids = logical_to_physical_map[topk_ids.long()].to(torch.int32)
        if out is not None:
            out[1].copy_(topk_ids)
            topk_ids = out[1]
    return topk_weights, topk_ids


@dataclass(frozen=True)
class _SigmoidBiasTopkChoice:
    """The sigmoid-bias top-k kernel a call selects, and what it applies itself."""

    kernel: Any
    spec: Any
    # It maps expert ids through the placement.
    mapped: bool
    # It gives the padded rows past ``num_token_non_padded`` no expert.
    bounded: bool
    # It writes caller output buffers.
    takes_buffers: bool


def _choose_sigmoid_bias_topk(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    partials: bool,
    bias_space: Literal["logit", "score"],
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    logical_to_physical_map: torch.Tensor | None,
    weights_dtype: torch.dtype,
    storage_dtype: torch.dtype,
    ids_dtype: torch.dtype,
    override: str | None,
    solution: str | None,
    bounded: bool,
) -> _SigmoidBiasTopkChoice:
    """Select the kernel :func:`_moe_sigmoid_bias_topk` runs for validated inputs."""
    tokens, experts = router_logits.shape
    explicit = override is not None or solution is not None
    if not explicit and not _gluon_eligible(router_logits, correction_bias, topk):
        solution = "torch"

    signature = format_signature(router_logits=dense_tensor_format(router_logits.dtype))
    traits = {
        "tokens": tokens,
        "experts": experts,
        "topk": topk,
        "bias_dtype": correction_bias.dtype,
        "inputs_contiguous": router_logits.is_contiguous()
        and correction_bias.is_contiguous(),
        "normalize_topk_weights": normalize_topk_weights,
        "routed_scaling_factor": routed_scaling_factor,
        # Automatic routing selects by the request, so FP32 storage of a BF16 request keeps its kernel; explicit picks by storage.
        "weights_dtype": storage_dtype if explicit else weights_dtype,
        "ids_dtype": ids_dtype,
    }
    feature_set: set[str] = set()
    if bounded:
        feature_set.add("num_token_non_padded")
    if bias_space == "logit":
        feature_set.add("logit_bias_space")
    if partials:
        feature_set.add("logit_partials")
    features = frozenset(feature_set) if feature_set else None

    def choice(kernel: Any, *, mapped: bool, bounded: bool) -> _SigmoidBiasTopkChoice:
        spec = KernelRegistry.get().get_by_name(kernel.name)
        takes_buffers = spec is not None and True in spec.traits.get(
            "supports_output_buffers", frozenset({False})
        )
        # The MiniMax router takes its reference path, without buffers, past its fused shapes.
        if kernel.name == MINIMAX_SIGMOID_BIAS_TOPK:
            takes_buffers = takes_buffers and minimax_topk_fuses(experts, topk)
        return _SigmoidBiasTopkChoice(kernel, spec, mapped, bounded, takes_buffers)

    if logical_to_physical_map is not None and (
        (override is not None and override.endswith("_mapped"))
        or (
            logical_to_physical_map.dtype == torch.int32
            and solution is None
            and override is None
        )
    ):
        try:
            mapped_kernel = select_kernel(
                "moe",
                "sigmoid_bias_topk_mapped",
                signature,
                features=features,
                traits=traits,
                override=override,
            )
        except NoKernelFoundError:
            mapped_kernel = None
        if mapped_kernel is not None:
            return choice(mapped_kernel, mapped=True, bounded=bounded)

    try:
        kernel = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            features=features,
            traits=traits,
            override=override,
            solution=solution,
        )
        return choice(kernel, mapped=False, bounded=bounded)
    except NoKernelFoundError:
        if not bounded:
            raise
    # No kernel applies the row bound here (AMD's Gluon routes): take the
    # route an unpadded call takes and mask the padded rows after it.
    unbounded_features = feature_set - {"num_token_non_padded"}
    kernel = select_kernel(
        "moe",
        "sigmoid_bias_topk",
        signature,
        features=frozenset(unbounded_features) if unbounded_features else None,
        traits=traits,
        override=override,
        solution=solution,
    )
    return choice(kernel, mapped=False, bounded=False)


def sigmoid_bias_topk_writes_output_buffers(
    router_logits: torch.Tensor | RouterLogitPartials,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    bias_space: Literal["logit", "score"],
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    logical_to_physical_map: torch.Tensor | None,
    weights_dtype: torch.dtype,
    ids_dtype: torch.dtype,
    bounded: bool,
) -> bool:
    """Whether automatic biased sigmoid routing of these inputs writes caller buffers.

    :func:`moe_topk` writes its ``out`` buffers where the kernel it selects
    declares ``supports_output_buffers``, and returns them as they are for
    empty inputs; other kernels refuse buffers. Host-only: one selection.

    Args:
        router_logits: The logits, or their ``RouterLogitPartials``.
        correction_bias: Expert-selection bias ``[experts]``.
        topk: Experts selected per token.
        bias_space: As :func:`_moe_sigmoid_bias_topk`.
        routed_scaling_factor: Scale applied after optional normalization.
        normalize_topk_weights: Whether the selected scores are normalized.
        logical_to_physical_map: The static expert placement, or None.
        weights_dtype: The requested weight precision.
        ids_dtype: The buffers' expert-ID dtype.
        bounded: Whether the call bounds its rows (``num_token_non_padded``).
    """
    partials = isinstance(router_logits, RouterLogitPartials)
    logits = router_logits.partials[0] if partials else router_logits
    if logits.shape[0] == 0:
        return True
    return _choose_sigmoid_bias_topk(
        logits,
        correction_bias,
        topk,
        partials=partials,
        bias_space=bias_space,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        logical_to_physical_map=logical_to_physical_map,
        weights_dtype=weights_dtype,
        storage_dtype=weights_dtype,
        ids_dtype=ids_dtype,
        override=None,
        solution=None,
        bounded=bounded,
    ).takes_buffers


# ===-----------------------------------------------------------------------===#
# Routing and expert APIs
# ===-----------------------------------------------------------------------===#

from tokenspeed_kernel.ops.moe._triton.bf16 import (  # noqa: E402
    _check_route_tensors as _check_bf16_route_tensors,
)
from tokenspeed_kernel.ops.moe._triton.minimax_topk import (  # noqa: E402
    MINIMAX_SIGMOID_BIAS_TOPK,
    minimax_topk_fuses,
)
from tokenspeed_kernel.ops.moe._triton.kimi3_sigmoid_topk import (  # noqa: E402
    kimi3_sigmoid_bias_topk_sorted,
    kimi3_sorted_routing_accepts,
    kimi3_sorted_routing_fuses_shared_down,
    kimi3_sorted_routing_scratch,
    kimi3_sorted_routing_supported,
)
from tokenspeed_kernel.ops.moe._triton.sigmoid_topk_routing import (  # noqa: E402
    MAX_TOKENS as FUSED_ROUTING_MAX_TOKENS,
)
from tokenspeed_kernel.ops.moe.flashinfer import (  # noqa: E402
    PreparedNvfp4Routing,
    prepare_nvfp4_routing,
)
from tokenspeed_kernel.ops.moe.routed_norm import (  # noqa: E402
    gather_moe_routes,
    moe_finalize_add_shared,
    routed_input_scale_rmsnorm_sum,
    routed_input_scale_rmsnorm_sum_gathered,
    routed_sum_reduces_mailbox,
)
from tokenspeed_kernel.ops.moe.sorted_prefill import (  # noqa: E402
    moe_sorted_down,
    moe_sorted_gate_up,
    prepare_moe_sorted_down_weight,
    warmup_moe_sorted_prefill,
)


def moe_sigmoid_bias_topk_routing(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    local_expert_offset: int,
    num_local_experts: int,
    routing: object,
    enable_pdl: bool,
    *,
    bias_space: Literal["logit", "score"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select experts as ``moe_sigmoid_bias_topk`` does and fill ``routing`` in the same launch.

    Serves at most ``FUSED_ROUTING_MAX_TOKENS`` tokens, the batches where one
    program beats the separate top-k and routing kernels. ``routing`` is a
    flashinfer trtllm-gen routing metadata slot the expert GEMMs will read.
    """
    kernel = select_kernel(
        "moe",
        "sigmoid_bias_topk_routing",
        format_signature(router_logits=dense_tensor_format(router_logits.dtype)),
    )
    return kernel(
        router_logits=router_logits,
        correction_bias=correction_bias,
        topk=topk,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        local_expert_offset=local_expert_offset,
        num_local_experts=num_local_experts,
        routing=routing,
        enable_pdl=enable_pdl,
        bias_space=bias_space,
    )


logger = logging.getLogger(__name__)

if current_platform().is_npu:
    import tokenspeed_kernel.ops.moe.ascend  # noqa: F401


def _assert_indices_in_range(
    indices: torch.Tensor,
    upper_bound: int,
    name: str,
) -> None:
    valid = ((indices >= 0) & (indices < upper_bound)).all()
    message = f"{name} entries must be in [0, {upper_bound})"
    if indices.device.type == "cpu":
        if not bool(valid.item()):
            raise ValueError(message)
    else:
        torch._assert_async(valid, message)


def _routing_kind(
    correction_bias: torch.Tensor | None,
    hash_indices_table: torch.Tensor | None,
) -> str:
    if hash_indices_table is not None:
        return "hash"
    if correction_bias is not None:
        return "bias"
    return "plain"


def moe_topk(
    router_logits: torch.Tensor | RouterLogitPartials | None,
    top_k: int,
    score_function: Literal["softmax", "sigmoid", "sqrt_softplus"],
    selection_method: Literal["topk", "hash"],
    renormalize: bool,
    routed_scaling_factor: float | None,
    correction_bias: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    logical_to_physical_map: torch.Tensor | None = None,
    topk_indices_dtype: torch.dtype = torch.int32,
    topk_weights_dtype: torch.dtype = torch.float32,
    override: str | None = None,
    solution: str | None = None,
    hidden_states: torch.Tensor | None = None,
    gate_weight: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    prepared_routing: object | None = None,
    num_token_non_padded: torch.Tensor | None = None,
    image_bias: torch.Tensor | None = None,
    image_token_mask: torch.Tensor | None = None,
    random_routing: tuple[torch.Tensor, int] | None = None,
    bias_space: Literal["logit", "score"] | None = None,
    *,
    token_mask: torch.Tensor | None = None,
    expert_dispatch: tuple[ExpertDispatch, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce expert weights and ids using a registered MoE TopK kernel.

    Sqrt-softplus and biased sigmoid routing may pass `hidden_states` and
    `gate_weight` instead of `router_logits`. A fused router GEMM and top-k
    kernel is then selected, and NoKernelFoundError is raised when none serves
    the inputs. The fused sigmoid kernels round the logits to the router
    weight's dtype, as the separate GEMM does.

    Correction bias affects selection only; returned weights are gathered from
    the unbiased scores. Hash routing uses the checkpoint table for expert ids.

    Args:
        router_logits: Router logits shaped [tokens, experts], or None when
            `hidden_states` and `gate_weight` are given. Biased sigmoid routing
            also takes ``RouterLogitPartials``, added in slice order by a
            kernel declaring ``logit_partials``.
        top_k: Number of experts selected for each token.
        score_function: Transformation from router logits to routing scores.
        selection_method: Select experts by score or token hash.
        renormalize: Whether selected routing weights sum to one.
        routed_scaling_factor: Optional scale applied to selected weights.
        correction_bias: Optional selection-only bias shaped [experts] or
            [tokens, experts].
        hash_indices_table: Optional token-id to expert-id table.
        input_ids: Token ids used with hash_indices_table.
        logical_to_physical_map: Optional expert-id map for sigmoid routing.
        topk_indices_dtype: Integer dtype for returned expert ids.
        topk_weights_dtype: Floating-point precision of the routing weights,
            which selects the sigmoid-bias kernel automatically; supplied
            buffers may store it in FP32. Sqrt-softplus scoring, normalization
            and scaling use FP32; CUDA and Triton can write BF16 directly after
            scaling.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.
        hidden_states: Optional activations shaped [tokens, hidden].
        gate_weight: Optional router weight shaped [experts, hidden].
        out: Optional (weights, ids) output buffers for biased sigmoid
            routing over logits or fused sqrt-softplus routing. IDs must use
            topk_indices_dtype. Weights use the supplied buffer's precision;
            FP32 storage of a BF16 sigmoid request keeps its FP32 values, and
            the BF16 request's kernel unless ``override`` or ``solution`` pins
            one, which then matches the storage. Omission allocates the
            outputs in the selected kernel.
        random_routing: Optional (valid rows, EP rank) for fused random routing.
            Active rows receive distinct random expert IDs and raw random weights.
            Other rows receive no experts. The rank selects the random stream.
        expert_dispatch: Optional ``(ExpertDispatch, ep_rank)`` pair for fused
            sqrt-softplus routing to map selected logical experts directly to
            physical replica slots inside the router launch.
        prepared_routing: The experts' routing buffers (``moe_plan``'s
            ``prepare_routing``) for a fused router kernel to fill in the
            same launch. Only forwarded when given; kernels that cannot fill
            them reject it. Fused sqrt-softplus accepts MaskedGateRouting to
            mask inactive rows and optionally map selected IDs to physical slots.
        num_token_non_padded: Optional [1] INT32 device count of the leading
            rows biased sigmoid routing routes from router logits; later rows
            (a padded graph's filler) get ids -1 and weights 0.
        image_bias: Optional ``[experts]`` selection bias for fused
            sqrt-softplus routing that replaces ``correction_bias`` on the
            rows ``image_token_mask`` marks (multimodal image tokens).
        image_token_mask: Boolean ``[tokens]`` mask paired with
            ``image_bias``.
        token_mask: Optional contiguous boolean ``[tokens]`` live-row mask for
            fused sqrt-softplus routing; rows marked False receive expert ID
            ``-1`` and weight ``0.0`` in every slot.
    Returns:
        Weights and expert ids shaped [tokens, top_k], using the requested
        output dtypes, or the supplied out buffers.
    """
    if isinstance(prepared_routing, MaskedGateRouting):
        rows = prepared_routing.valid_rows
        dispatch = prepared_routing.dispatch
        if (
            score_function != "sqrt_softplus"
            or selection_method != "topk"
            or router_logits is not None
            or hidden_states is None
            or gate_weight is None
            or random_routing is not None
            or rows.shape != hidden_states.shape[:1]
            or rows.dtype != torch.bool
            or rows.device != hidden_states.device
            or not rows.is_contiguous()
            or (
                prepared_routing.random_rank is not None
                and prepared_routing.random_rank < 0
            )
        ):
            raise ValueError(
                "Masked gate routing requires fused sqrt-softplus and one boolean per token"
            )
        if dispatch is not None and (
            dispatch.replicas.shape[0] != gate_weight.shape[0]
            or dispatch.max_replicas == 0
            or dispatch.replicas.device != rows.device
            or dispatch.num_replicas.device != rows.device
        ):
            raise ValueError(
                "Gate dispatch requires colocated replica tables for every expert"
            )
    if random_routing is not None:
        valid_rows, ep_rank = random_routing
        if (
            router_logits is not None
            or hidden_states is None
            or gate_weight is None
            or score_function != "sqrt_softplus"
            or selection_method != "topk"
            or valid_rows.shape != hidden_states.shape[:1]
            or valid_rows.dtype != torch.bool
            or valid_rows.device != hidden_states.device
            or not valid_rows.is_contiguous()
            or ep_rank < 0
        ):
            raise ValueError(
                "Random routing requires a fused router, a contiguous boolean per row and a nonnegative EP rank"
            )
    if isinstance(router_logits, RouterLogitPartials) and score_function != "sigmoid":
        raise ValueError("Only biased sigmoid routing takes router logit partials")
    if expert_dispatch is not None:
        if not isinstance(expert_dispatch, tuple) or len(expert_dispatch) != 2:
            raise ValueError(
                "expert_dispatch must be an (ExpertDispatch, ep_rank) pair"
            )
        dispatch, ep_rank = expert_dispatch
        if (
            score_function != "sqrt_softplus"
            or selection_method != "topk"
            or router_logits is not None
            or hidden_states is None
            or gate_weight is None
            or prepared_routing is not None
            or random_routing is not None
            or logical_to_physical_map is not None
            or not isinstance(dispatch, ExpertDispatch)
            or isinstance(ep_rank, bool)
            or not isinstance(ep_rank, int)
            or ep_rank < 0
        ):
            raise ValueError(
                "expert_dispatch requires fused sqrt-softplus routing with an "
                "ExpertDispatch and a non-negative EP rank"
            )
        if (
            dispatch.replicas.shape[0] != gate_weight.shape[0]
            or dispatch.max_replicas == 0
            or dispatch.replicas.device != hidden_states.device
            or dispatch.num_replicas.device != hidden_states.device
        ):
            raise ValueError(
                "expert_dispatch requires colocated replica tables for every expert"
            )
    if token_mask is not None:
        if (
            score_function != "sqrt_softplus"
            or selection_method != "topk"
            or router_logits is not None
            or hidden_states is None
            or gate_weight is None
            or prepared_routing is not None
            or random_routing is not None
            or logical_to_physical_map is not None
            or token_mask.shape != hidden_states.shape[:1]
            or token_mask.dtype != torch.bool
            or not token_mask.is_contiguous()
            or token_mask.device != hidden_states.device
        ):
            raise ValueError(
                "token_mask requires fused sqrt-softplus routing and a "
                "contiguous boolean per token on hidden_states' device"
            )
    if selection_method not in {"topk", "hash"}:
        raise ValueError(f"unsupported MoE selection method: {selection_method!r}")
    if selection_method == "hash":
        if correction_bias is not None:
            raise ValueError("hash selection does not accept correction_bias")
        if hash_indices_table is None or input_ids is None:
            raise ValueError("hash selection requires hash_indices_table and input_ids")
    elif hash_indices_table is not None or input_ids is not None:
        raise ValueError("hash routing inputs require hash selection")
    if topk_indices_dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_indices_dtype must be torch.int32 or torch.int64")
    if not topk_weights_dtype.is_floating_point:
        raise ValueError("topk_weights_dtype must be a floating-point dtype")
    if score_function == "sigmoid":
        if bias_space not in ("logit", "score"):
            raise ValueError(
                "sigmoid routing requires an explicit bias_space ('logit' or "
                f"'score'), got {bias_space!r}"
            )
        if bias_space == "logit" and router_logits is None:
            raise ValueError(
                "bias_space='logit' is supported only for sigmoid routing over "
                "router_logits"
            )
    elif bias_space is not None:
        raise ValueError(
            f"bias_space applies only to sigmoid routing, got {bias_space!r} "
            f"for {score_function!r}"
        )
    if num_token_non_padded is not None and (
        score_function != "sigmoid" or router_logits is None
    ):
        raise ValueError("Only biased sigmoid top-k of router logits bounds its rows")
    if (image_bias is None) != (image_token_mask is None):
        raise ValueError("image_bias and image_token_mask must be supplied together")
    if image_bias is not None and (
        router_logits is not None or score_function != "sqrt_softplus"
    ):
        raise ValueError("image_bias requires fused sqrt_softplus routing")
    if out is not None:
        fused_sqrt = (
            score_function == "sqrt_softplus"
            and selection_method == "topk"
            and router_logits is None
        )
        if score_function != "sigmoid" and not fused_sqrt:
            raise ValueError(
                "Routing output buffers require biased sigmoid or fused sqrt-softplus top-k"
            )
        if fused_sqrt and out[0].dtype != topk_weights_dtype:
            raise ValueError("Routing weight output must match topk_weights_dtype")
        if out[1].dtype != topk_indices_dtype:
            raise ValueError("Routing expert-ID output must match topk_indices_dtype")

    if router_logits is None and (
        hidden_states is None
        or gate_weight is None
        or score_function not in ("sqrt_softplus", "sigmoid")
    ):
        raise ValueError(
            "router_logits may only be omitted for sqrt_softplus or sigmoid "
            "routing with hidden_states and gate_weight"
        )
    scaling_factor = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    if score_function == "softmax":
        if selection_method != "topk":
            raise ValueError("softmax routing only supports topk selection")
        if correction_bias is not None:
            raise ValueError("softmax routing does not accept correction_bias")
        if logical_to_physical_map is not None:
            raise ValueError("softmax routing does not accept an expert-id map")
        topk_weights, topk_ids = _moe_softmax_topk(
            router_logits,
            top_k,
            topk_indices_dtype=topk_indices_dtype,
            renormalize=renormalize,
            routed_scaling_factor=scaling_factor,
            override=override,
            solution=solution,
        )
        return topk_weights.to(topk_weights_dtype), topk_ids

    if score_function == "sigmoid":
        if selection_method != "topk":
            raise ValueError("sigmoid routing only supports topk selection")
        if correction_bias is None:
            raise ValueError("sigmoid routing requires correction_bias")
        if prepared_routing is not None and router_logits is not None:
            raise ValueError("only a fused router top-k fills prepared routing")
        if router_logits is None:
            if logical_to_physical_map is not None or out is not None:
                raise ValueError(
                    "fused sigmoid router top-k takes no expert-id map or "
                    "output buffers"
                )
            if correction_bias.shape != (gate_weight.shape[0],):
                raise ValueError("fused sigmoid router top-k requires a [experts] bias")
            return _fused_router_topk(
                hidden_states,
                gate_weight,
                top_k,
                "sigmoid",
                renormalize,
                correction_bias,
                None,
                None,
                scaling_factor,
                topk_weights_dtype,
                topk_indices_dtype,
                override,
                solution,
                prepared_routing,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        topk_weights, topk_ids = _moe_sigmoid_bias_topk(
            router_logits,
            correction_bias,
            top_k,
            routed_scaling_factor=scaling_factor,
            normalize_topk_weights=renormalize,
            logical_to_physical_map=logical_to_physical_map,
            weights_dtype=topk_weights_dtype,
            override=override,
            solution=solution,
            out=out,
            num_token_non_padded=num_token_non_padded,
            bias_space=bias_space,
        )
        return topk_weights, topk_ids.to(topk_indices_dtype)

    if score_function != "sqrt_softplus":
        raise ValueError(f"unsupported MoE score function: {score_function!r}")
    if logical_to_physical_map is not None:
        raise ValueError("sqrt_softplus routing does not accept an expert-id map")
    fused = router_logits is None
    if fused:
        router_like = hidden_states
        tokens, experts = hidden_states.shape[0], gate_weight.shape[0]
    else:
        router_like = router_logits
        if router_logits.ndim != 2:
            raise ValueError("router_logits must have shape [tokens, experts]")
        tokens, experts = router_logits.shape
    if not router_like.is_floating_point():
        raise ValueError("router_logits must be a floating-point tensor")
    if not 0 < top_k <= experts:
        raise ValueError(f"top_k must be in [1, {experts}], got {top_k}")
    valid_bias_shapes = {(experts,), (tokens, experts)}
    if (
        correction_bias is not None
        and tuple(correction_bias.shape) not in valid_bias_shapes
    ):
        raise ValueError(
            f"correction_bias must have shape [{experts}] or [{tokens}, {experts}]"
        )
    if hash_indices_table is not None:
        if (
            hash_indices_table.ndim != 2
            or hash_indices_table.shape[0] == 0
            or hash_indices_table.shape[1] != top_k
        ):
            raise ValueError("hash_indices_table must have shape [vocabulary, top_k]")
        if hash_indices_table.dtype not in (torch.int32, torch.int64):
            raise ValueError("hash_indices_table must have dtype int32 or int64")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must have dtype int32 or int64")
        if input_ids.numel() != tokens:
            raise ValueError(f"input_ids must contain {tokens} token ids")
        if hash_indices_table.device != router_like.device:
            raise ValueError(
                "hash_indices_table must be on the same device as router_logits"
            )
        if input_ids.device != router_like.device:
            raise ValueError("input_ids must be on the same device as router_logits")
        _assert_indices_in_range(input_ids, hash_indices_table.shape[0], "input_ids")
        safe_input_ids = input_ids.clamp(0, hash_indices_table.shape[0] - 1)
        selected_experts = hash_indices_table[safe_input_ids.reshape(-1).long()]
        _assert_indices_in_range(selected_experts, experts, "hash_indices_table")
        input_ids = safe_input_ids

    routing_kind = _routing_kind(correction_bias, hash_indices_table)
    per_token_bias = correction_bias is not None and correction_bias.ndim == 2
    if prepared_routing is not None and not isinstance(
        prepared_routing, MaskedGateRouting
    ):
        raise ValueError("Unsupported prepared routing for sqrt-softplus")
    if fused:
        if per_token_bias:
            raise ValueError("fused router top-k does not accept per-token bias")
        return _fused_router_topk(
            hidden_states,
            gate_weight,
            top_k,
            score_function,
            renormalize,
            correction_bias,
            hash_indices_table,
            input_ids,
            scaling_factor,
            topk_weights_dtype,
            topk_indices_dtype,
            override,
            solution,
            prepared_routing,
            image_bias,
            image_token_mask,
            token_mask,
            out,
            random_routing,
            expert_dispatch,
        )
    traits = {
        "tokens": int(tokens),
        "experts": experts,
        "top_k": int(top_k),
        "renormalize": bool(renormalize),
        "routing_kind": routing_kind,
        "score_function": score_function,
    }
    signature = format_signature(router_logits=dense_tensor_format(router_logits.dtype))
    if per_token_bias and solution not in {None, "torch"}:
        raise ValueError(
            f"per-token correction bias does not support solution {solution!r}"
        )
    if per_token_bias and override not in {
        None,
        "torch",
        "torch_sqrt_softplus_topk",
    }:
        raise ValueError(
            f"per-token correction bias does not support override {override!r}"
        )
    routing_solution = "torch" if per_token_bias else solution
    kernel = select_kernel(
        "moe",
        "topk",
        signature,
        traits=traits,
        override=override,
        solution=routing_solution,
    )
    shape_params = {
        "tokens": int(tokens),
        "experts": int(experts),
        "top_k": int(top_k),
        "renormalize": bool(renormalize),
        "routing_kind": routing_kind,
        "score_function": score_function,
    }
    ShapeCapture.get().record(
        "moe",
        "topk",
        kernel.name,
        router_logits.dtype,
        shape_params,
    )
    with kernel_scope(
        "moe",
        "topk",
        router_logits.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        if tokens == 0:
            return (
                torch.empty(
                    (0, top_k), dtype=topk_weights_dtype, device=router_logits.device
                ),
                torch.empty(
                    (0, top_k), dtype=topk_indices_dtype, device=router_logits.device
                ),
            )
        topk_weights, topk_ids, _ = kernel(
            router_logits,
            top_k,
            renormalize,
            correction_bias,
            hash_indices_table,
            input_ids,
            False,
            scaling_factor,
            (
                topk_weights_dtype
                if topk_weights_dtype in (torch.float32, torch.bfloat16)
                else torch.float32
            ),
        )
        return topk_weights.to(topk_weights_dtype), topk_ids.to(topk_indices_dtype)


def _fused_router_topk(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    top_k: int,
    score_function: str,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    hash_indices_table: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    scaling_factor: float,
    topk_weights_dtype: torch.dtype,
    topk_indices_dtype: torch.dtype,
    override: str | None,
    solution: str | None,
    prepared_routing: object | None,
    image_bias: torch.Tensor | None,
    image_token_mask: torch.Tensor | None,
    token_mask: torch.Tensor | None,
    out: tuple[torch.Tensor, torch.Tensor] | None,
    random_routing: tuple[torch.Tensor, int] | None,
    expert_dispatch: tuple[ExpertDispatch, int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route ``hidden_states`` with a fused router GEMM and top-k kernel."""
    routing_kind = _routing_kind(correction_bias, hash_indices_table)
    feature_set: set[str] = set()
    if isinstance(prepared_routing, MaskedGateRouting):
        feature_set.add("masked_routing")
    elif random_routing is not None:
        feature_set.add("random_routing")
    if expert_dispatch is not None:
        feature_set.add("expert_dispatch")
    if token_mask is not None:
        feature_set.add("token_mask")
    features = frozenset(feature_set)
    kernel, fused_traits = _router_topk_kernel(
        hidden_states,
        gate_weight,
        top_k,
        renormalize,
        routing_kind,
        score_function,
        has_out=out is not None,
        has_image_bias=image_bias is not None,
        override=override,
        solution=solution,
        features=features,
    )
    ShapeCapture.get().record(
        "moe", "router_topk", kernel.name, hidden_states.dtype, fused_traits
    )
    with kernel_scope(
        "moe",
        "router_topk",
        hidden_states.dtype,
        kernel_name=kernel.name,
        **fused_traits,
    ):
        # Kernels see the optional arguments only when given; the traits and
        # features above select kernels that take them.
        prepared_kwargs = (
            {"prepared_routing": prepared_routing}
            if prepared_routing is not None
            else {}
        )
        if image_bias is not None:
            prepared_kwargs["image_bias"] = image_bias
            prepared_kwargs["image_token_mask"] = image_token_mask
        if token_mask is not None:
            prepared_kwargs["token_mask"] = token_mask
        if expert_dispatch is not None:
            prepared_kwargs["expert_dispatch"] = expert_dispatch
        if out is not None:
            prepared_kwargs["out"] = out
        topk_weights, topk_ids = kernel(
            hidden_states,
            gate_weight,
            top_k,
            renormalize,
            correction_bias,
            hash_indices_table,
            input_ids,
            scaling_factor,
            **prepared_kwargs,
            **(
                {"random_routing": random_routing} if random_routing is not None else {}
            ),
        )
        if out is not None:
            # The kernel wrote the caller's buffers, in their precision.
            return out
        return topk_weights.to(topk_weights_dtype), topk_ids.to(topk_indices_dtype)


def _router_topk_kernel(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    top_k: int,
    renormalize: bool,
    routing_kind: str,
    score_function: str,
    *,
    has_out: bool,
    has_image_bias: bool,
    override: str | None,
    solution: str | None,
    features: frozenset[str],
):
    traits = {
        "tokens": int(hidden_states.shape[0]),
        "experts": int(gate_weight.shape[0]),
        "hidden": int(hidden_states.shape[1]),
        "top_k": int(top_k),
        "renormalize": bool(renormalize),
        "routing_kind": routing_kind,
        "mega_gate_geometry": (
            hidden_states.shape[0] <= (1 << 20)
            and 0 < hidden_states.shape[1]
            and hidden_states.shape[1] % 128 == 0
            and 0 < gate_weight.shape[0] <= 512
            and gate_weight.shape[0] % 4 == 0
            and top_k <= 32
        ),
        "score_function": score_function,
        "supports_image_bias": has_image_bias,
        "supports_out": has_out,
    }
    kernel = select_kernel(
        "moe",
        "router_topk",
        format_signature(
            hidden_states=dense_tensor_format(hidden_states.dtype),
            gate_weight=dense_tensor_format(gate_weight.dtype),
        ),
        traits=traits,
        features=features,
        override=override,
        solution=solution,
    )
    return kernel, traits


def _normalize_weight_dtype(weight_dtype: str) -> str:
    if weight_dtype in {"bf16", "fp16", "float16", "bfloat16", "unquantized"}:
        return "unquant"
    return weight_dtype


def _uses_all_to_all_ep(a2a_backend: str | None) -> bool:
    return a2a_backend not in {None, "none"}


def _validate_a2a_backend(a2a_backend: str | None) -> None:
    if a2a_backend in {None, "none", "deepep", "gluon_petit"}:
        return
    raise NotImplementedError(f"MoE all-to-all backend is unsupported: {a2a_backend}")


def _validate_routing_mode(routing_mode: str | None) -> None:
    if routing_mode in {None, "kernel_routing", "precomputed_topk"}:
        return
    raise ValueError(
        f"routing_mode must be 'kernel_routing' or 'precomputed_topk', "
        f"got {routing_mode!r}"
    )


def _validate_deepep_mode(a2a_backend: str | None, deepep_mode: str | None) -> None:
    if deepep_mode is None:
        return
    if deepep_mode not in {"auto", "normal", "low_latency"}:
        raise ValueError(
            "deepep_mode must be 'auto', 'normal' or 'low_latency', got "
            f"{deepep_mode!r}"
        )
    if not _uses_all_to_all_ep(a2a_backend):
        raise ValueError(
            f"deepep_mode={deepep_mode!r} requires an all-to-all backend, got "
            f"a2a_backend={a2a_backend!r}"
        )


def _validate_selected_deepep_mode(
    a2a_backend: str | None,
    deepep_mode: str | None,
    kernel_name: str,
    kernel_traits: dict[str, frozenset[Any]],
) -> None:
    """Reject a selected DeepEP kernel that lacks a requested collective leg."""
    if a2a_backend != "deepep":
        return
    supported_modes = kernel_traits.get("deepep_modes")
    if supported_modes is None:
        return

    requested_mode = deepep_mode or "auto"
    required_modes = (
        frozenset({"normal", "low_latency"})
        if requested_mode == "auto"
        else frozenset({requested_mode})
    )
    if required_modes.issubset(supported_modes):
        return

    supported = ", ".join(sorted(supported_modes))
    auto_note = (
        " 'auto' requires both normal and low_latency legs."
        if requested_mode == "auto"
        else ""
    )
    raise ValueError(
        f"MoE kernel {kernel_name!r} does not support "
        f"deepep_mode={requested_mode!r}; supported modes: {supported}."
        f"{auto_note}"
    )


def _validate_combine_order(
    combine_order: str, kernel_name: str, kernel_traits: dict[str, frozenset[Any]]
) -> None:
    """Reject a selected apply kernel that cannot combine in the planned order.

    A kernel that declares ``combine_order`` must list the planned value. A
    kernel that declares nothing serves ``"rank"`` (the caller reduces) but
    cannot serve ``"slot"``, which only an in-kernel EP exchange provides.
    """
    declared = kernel_traits.get("combine_order")
    if declared is None:
        if combine_order == "slot":
            raise ValueError(
                f"MoE kernel {kernel_name!r} does not declare the combine_order "
                "trait: it returns a per-rank partial for the caller's "
                "rank-ordered reduction and cannot fold the top-k slots across "
                "the EP group itself (combine_order='slot'); select a kernel "
                "declaring the trait through solution="
            )
        return
    if combine_order not in declared:
        supported = ", ".join(sorted(declared))
        raise ValueError(
            f"MoE kernel {kernel_name!r} does not support "
            f"combine_order={combine_order!r}; supported orders: {supported}"
        )


def _build_traits(
    *,
    weight_dtype: str,
    activation: str | None,
    requires_deferred_finalize: bool,
    routing_mode: str | None,
    a2a_backend: str | None,
    ep_size: int | None,
    ispp: int | None,
    hidden: int | None,
    num_experts: int | None,
    top_k: int | None,
    swiglu_form: str | None,
    activation_clamped: bool,
    expert_id_repeats: bool,
    fp8_scale_block_shape: tuple[int, int] | None,
    internal_activation_dtype: str | None,
    expert_layout: str | None,
    with_bias: bool,
    combine_order: str,
) -> dict[str, Any]:
    if internal_activation_dtype is None:
        internal_activation_dtype = "input"

    traits: dict[str, Any] = {"weight_dtype": weight_dtype}
    if expert_layout is not None:
        # Seller-declared: excludes kernels declaring another bank layout.
        traits["expert_layout"] = expert_layout
    # Unknown counts must not admit a kernel restricted to particular counts.
    traits["num_experts"] = num_experts
    traits["top_k"] = top_k
    # Seller-declared: excludes only kernels declaring another order; the
    # post-selection check turns a silent kernel down for "slot".
    traits["combine_order"] = combine_order
    if activation is not None:
        traits["activation"] = activation
    if requires_deferred_finalize:
        traits["supports_deferred_finalize"] = True
    else:
        # Excludes the kernels that only return per-route outputs.
        traits["supports_finalize"] = True
    if routing_mode is not None:
        traits["routing_mode"] = routing_mode

    all_to_all_ep = _uses_all_to_all_ep(a2a_backend)
    traits["supports_all_to_all_ep"] = all_to_all_ep
    traits["a2a_backend"] = a2a_backend
    if all_to_all_ep or (ep_size is not None and ep_size > 1):
        traits["supports_ep"] = True
    if ep_size is not None:
        # ``supports_ep`` distinguishes EP from non-EP plans. Keep the exact
        # degree as a separate selection trait so narrowly tuned EP kernels
        # (for example the gfx950 K3 EP8 Gluon path) do not become automatic
        # winners for unvalidated EP degrees.
        traits["ep_size"] = int(ep_size)

    if ispp is not None:
        traits["ispp"] = int(ispp)
    if hidden is not None:
        traits["hidden"] = int(hidden)
    if swiglu_form is not None:
        traits["swiglu_form"] = swiglu_form
    traits["activation_clamped"] = activation_clamped
    if expert_id_repeats:
        traits["expert_id_repeats"] = True
    if fp8_scale_block_shape is not None:
        traits["fp8_scale_block_shape"] = tuple(fp8_scale_block_shape)
    traits["internal_activation_dtype"] = internal_activation_dtype
    if with_bias:
        traits["supports_bias"] = True
    return traits


def _select_moe_apply(
    input_dtype: torch.dtype,
    traits: dict[str, Any],
    solution: str | None,
    features: frozenset[str],
):
    signature = format_signature(x=dense_tensor_format(input_dtype))
    if "batch_invariant" in features:
        selected = KernelPlan.select(
            "moe",
            "apply",
            signature,
            features=features,
            static_traits=traits,
            variable_traits=frozenset({"m", "num_tokens", "batch_size"}),
            solution=solution,
            # A kernel serves these requests only when it declares them.
            declared_traits=frozenset(
                name
                for name, requested in (
                    ("combine_order", traits["combine_order"] == "slot"),
                    ("expert_layout", "expert_layout" in traits),
                )
                if requested
            ),
            ignore_layout=True,
        )
        return selected.kernel, selected.spec
    kernel = select_kernel(
        "moe",
        "apply",
        signature,
        traits=traits,
        solution=solution,
        features=features,
        ignore_layout=True,
    )
    apply_spec = KernelRegistry.get().get_by_name(kernel.name)
    if apply_spec is None:
        raise RuntimeError(f"Kernel spec not found for selected kernel {kernel.name}")
    return kernel, apply_spec


@functools.cache
def _log_fp32_correction_bias_fallback(kernel_name: str) -> None:
    logger.info(
        f"MoE kernel {kernel_name} cannot add the correction bias in FP32 while "
        "routing; layers that need it plan precomputed top-k"
    )


def relu2_moe_routes(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_start: int,
    up: torch.Tensor,
    down: torch.Tensor,
    up_scale: torch.Tensor | None,
    down_scale: torch.Tensor | None,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Return the unweighted squared-ReLU MLP result for every route.

    The up projection rounds to BF16 before its positive part is squared in
    FP32. The squared activation rounds back to BF16 for the down projection,
    including when output_dtype is FP32.

    Args:
        x: Contiguous BF16 input [tokens, hidden].
        topk_ids: Global expert IDs [tokens, top_k].
        expert_start: First global expert owned on this EP rank.
        up, down: Local BF16 weights [expert, input, output] or MXFP4
            weights [expert, output, input / 2] with two elements per byte.
        up_scale, down_scale: E8M0 bytes for each 32 input elements of MXFP4
            weights. Both are absent for BF16.
        output_dtype: BF16 for complete projections or FP32 for a TP reduction.

    Returns:
        Contiguous [tokens * top_k, hidden] projections. Nonlocal rows are zero.
    """
    if x.ndim != 2 or topk_ids.ndim != 2 or topk_ids.size(0) != x.size(0):
        raise ValueError("Expected x [tokens, hidden] and topk_ids [tokens, top_k]")
    if up.ndim != 3 or down.ndim != 3:
        raise ValueError("Expert projection weights must be rank-three")
    experts = up.size(0)
    intermediate = up.size(1) if up_scale is not None else up.size(2)
    hidden = x.size(1)
    if experts < 1 or intermediate < 1 or hidden < 1 or topk_ids.size(1) < 1:
        raise ValueError("Expert, model, and top-k dimensions must be positive")
    if (up_scale is None) != (down_scale is None):
        raise ValueError("Both MXFP4 projections require scales")
    if up_scale is None:
        up_shape = (experts, hidden, intermediate)
        down_shape = (experts, intermediate, hidden)
    else:
        up_shape = (experts, intermediate, hidden // 2)
        down_shape = (experts, hidden, intermediate // 2)
    if up.shape != up_shape or down.shape != down_shape:
        raise ValueError("Incompatible expert projection shapes")
    if up_scale is not None and (
        hidden % 32
        or intermediate % 32
        or up_scale.shape != (experts, intermediate, hidden // 32)
        or down_scale.shape != (experts, hidden, intermediate // 32)
    ):
        raise ValueError("MXFP4 projections require one scale per 32 input elements")
    dtype = torch.uint8 if up_scale is not None else torch.bfloat16
    for weight in (up, down, up_scale, down_scale):
        if weight is not None and (
            weight.dtype != dtype
            or not weight.is_contiguous()
            or weight.device != x.device
        ):
            raise ValueError(
                f"Expert weights and scales must be contiguous {dtype} tensors on {x.device}"
            )
    if (
        not x.is_contiguous()
        or topk_ids.device != x.device
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "Expert routes require contiguous input and same-device integer expert IDs"
        )
    if output_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expert projections must return BF16 or FP32")
    kernel = select_kernel(
        "moe",
        "relu2_routes",
        dense_format_signature(("x",), (x.dtype,)),
        traits={
            "weight_dtype": "unquant" if up_scale is None else "mxfp4",
            "hidden": hidden,
            "ispp": intermediate,
            # Whether every row of x is reachable with 32-bit buffer offsets.
            "buffer_offsets_fit_int32": x.numel() * x.element_size() < 2**31,
        },
    )
    return kernel(
        x, topk_ids, expert_start, up, down, up_scale, down_scale, output_dtype
    )


def expert_norm_combine(
    routes: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: torch.Tensor,
    expert_start: int,
    eps: float,
) -> torch.Tensor:
    """Return the FP32 weighted sum of RMS-normalized expert rows.

    Each route rounds to BF16 before RMS normalization and gain application
    in FP32. The normalized row rounds to BF16 before its routing weight is
    applied and the result is accumulated in FP32.

    Args:
        routes: Local down projections [tokens * top_k, hidden].
        ids, weights: Global expert IDs and routing weights [tokens, top_k].
        scale: Per-expert FP32 RMSNorm weights [local_experts, hidden].
        expert_start: First global expert owned by this rank.
        eps: Additive variance epsilon for RMS normalization.

    Returns:
        FP32 [tokens, hidden] sum for the local experts.
    """
    if (
        ids.ndim != 2
        or ids.shape != weights.shape
        or scale.ndim != 2
        or routes.shape != (ids.numel(), scale.size(1))
    ):
        raise ValueError("Incompatible expert norm or routing shapes")
    if (
        ids.dtype not in (torch.int32, torch.int64)
        or scale.dtype != torch.float32
        or weights.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise TypeError(
            "Expected integer IDs, float32 scales and BF16/FP32 route weights"
        )
    if not all(
        t.device == routes.device and t.is_contiguous()
        for t in (routes, ids, weights, scale)
    ):
        raise ValueError(
            "Routed normalization requires contiguous tensors on the same device"
        )
    kernel = select_kernel(
        "moe", "expert_norm_combine", dense_format_signature(("x",), (routes.dtype,))
    )
    return kernel(routes, ids, weights, scale, expert_start, eps)


def bf16_moe_routes(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_start: int,
    output: torch.Tensor | None = None,
    *,
    batch_invariant: bool,
) -> torch.Tensor:
    """Return the unweighted BF16 output of every selected local expert.

    Each route row is the expert's down projection of its SwiGLU intermediate,
    before the routing weight is applied.

    Args:
        x: Contiguous BF16 hidden states ``[tokens, hidden]``.
        w13: Local concatenated gate/up weights ``[experts, 2I, hidden]``.
        w2: Local down weights ``[experts, hidden, I]``.
        topk_ids: Global selected expert ids ``[tokens, topk]``.
        expert_start: First global expert represented by ``w13`` and ``w2``.
        output: Optional caller-owned contiguous destination of
            ``tokens * topk * hidden`` elements with ``x``'s dtype that overlaps
            no input; every route row is overwritten.
        batch_invariant: Require a provider declaring the ``batch_invariant``
            feature, as bitwise numerics envelopes do.

    Returns:
        Route outputs ``[tokens, topk, hidden]`` (a view of ``output`` when
        given); routes to other ranks' experts are zero.
    """
    _check_bf16_route_tensors(x, w13, w2, topk_ids)
    if expert_start < 0:
        raise ValueError("expert_start must be non-negative")
    if output is not None:
        _check_bf16_route_destination(x, w13, w2, topk_ids, output)
        output = output.view(topk_ids.numel(), x.shape[1])
    num_tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    intermediate_size = w2.shape[2]
    kernel = _select_bf16_routes_kernel(
        x.dtype,
        hidden,
        intermediate_size,
        top_k,
        buffer_offsets_fit_int32=_bf16_route_offsets_fit_int32(
            num_tokens, top_k, hidden, intermediate_size, x.element_size()
        ),
        batch_invariant=batch_invariant,
    )
    return kernel(x, w13, w2, topk_ids, expert_start, output=output)


def _select_bf16_routes_kernel(
    dtype: torch.dtype,
    hidden: int,
    intermediate_size: int,
    top_k: int,
    *,
    buffer_offsets_fit_int32: bool,
    batch_invariant: bool,
) -> Callable[..., torch.Tensor]:
    return select_kernel(
        "moe",
        "routes",
        dense_format_signature(("x",), (dtype,)),
        features=frozenset({"batch_invariant"}) if batch_invariant else frozenset(),
        traits={
            "buffer_offsets_fit_int32": buffer_offsets_fit_int32,
            "hidden": hidden,
            "ispp": intermediate_size,
            "topk": top_k,
        },
    )


def _bf16_route_offsets_fit_int32(
    num_tokens: int,
    top_k: int,
    hidden: int,
    intermediate_size: int,
    element_size: int,
) -> bool:
    """Return whether every route buffer and expert weight stays under 2 GiB.

    Buffer loads and stores take 32-bit byte offsets. The largest route buffer
    is the output or the intermediate (``x`` is smaller than the output);
    weights are addressed from each expert's base, so one expert's gate/up
    projection bounds them.
    """
    route_elements = num_tokens * top_k * max(hidden, intermediate_size)
    expert_elements = 2 * intermediate_size * hidden
    return max(route_elements, expert_elements) * element_size < 2**31


def _check_bf16_route_destination(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Reject a route destination that is ill-shaped or overlaps a route input."""
    if (
        output.dtype != x.dtype
        or output.device != x.device
        or not output.is_contiguous()
    ):
        raise ValueError("route destination must be contiguous and match x")
    if output.numel() != topk_ids.numel() * x.shape[1]:
        raise ValueError("route destination must hold tokens * topk * hidden values")
    start = output.data_ptr()
    end = start + output.numel() * output.element_size()
    for tensor in (x, w13, w2, topk_ids):
        # Each kernel streams these inputs while it writes routes.
        first = tensor.data_ptr()
        if (
            output.numel()
            and tensor.numel()
            and first < end
            and start < first + tensor.numel() * tensor.element_size()
        ):
            raise ValueError("route destination must not overlap the route inputs")


# Token counts that compile the binaries a layer launches. The Gluon kernels
# take every batch-varying integer at runtime, so one count on each side of
# their 16-token decode/prefill switch would do. The rest is for the Triton
# fallback (unsupported widths or top-k), whose integer arguments do
# specialize: 1, multiples of 16 and other values on both sides of its own
# 16-token tile switch, with odd and even route counts. Its program count is
# also a constexpr, so small decode batches that do not fill the GPU may
# still compile once. On NVIDIA the deep-pipeline tile switch sits at 32
# routes per local expert instead, past these counts, so the first larger
# prefill batch there compiles once too.
# A kernel that switches binaries at a larger count of its own lists the counts
# past these in ``_tokenspeed_warmup_token_counts``, in ascending order.
_BF16_ROUTES_WARMUP_TOKENS = (1, 2, 16, 17, 18, 32)


def bf16_moe_routes_warmup(
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    expert_start: int,
    *,
    max_num_tokens: int,
    batch_invariant: bool,
) -> None:
    """Compile the route kernels a layer can launch, before graph capture.

    Args:
        w13: Local gate/up weights ``[experts, 2I, hidden]``.
        w2: Local down weights ``[experts, hidden, I]``.
        top_k: Routes per token.
        expert_start: First global expert represented by the weights.
        max_num_tokens: Largest token count the layer routes.
        batch_invariant: Passed to :func:`bf16_moe_routes`.
    """
    num_experts, _, hidden = w13.shape
    intermediate_size = w2.shape[2]
    small_batch_kernel = _select_bf16_routes_kernel(
        w13.dtype,
        hidden,
        intermediate_size,
        top_k,
        buffer_offsets_fit_int32=True,
        batch_invariant=batch_invariant,
    )
    token_counts = _BF16_ROUTES_WARMUP_TOKENS + getattr(
        small_batch_kernel.impl, "_tokenspeed_warmup_token_counts", ()
    )
    # Batches past the 2 GiB offset bound select another kernel. Its binaries
    # depend only on token classes the counts below already cover above 16
    # tokens, so compile it on those counts too.
    large_batch_kernel = None
    if not _bf16_route_offsets_fit_int32(
        max_num_tokens, top_k, hidden, intermediate_size, w13.element_size()
    ):
        large_batch_kernel = _select_bf16_routes_kernel(
            w13.dtype,
            hidden,
            intermediate_size,
            top_k,
            buffer_offsets_fit_int32=False,
            batch_invariant=batch_invariant,
        )
        if large_batch_kernel.name == small_batch_kernel.name:
            large_batch_kernel = None
    for num_tokens in token_counts:
        if num_tokens > max_num_tokens:
            break
        topk_ids = (
            torch.arange(num_tokens * top_k, dtype=torch.int32, device=w13.device)
            % num_experts
            + expert_start
        ).view(num_tokens, top_k)
        x = torch.zeros((num_tokens, hidden), dtype=w13.dtype, device=w13.device)
        bf16_moe_routes(
            x, w13, w2, topk_ids, expert_start, batch_invariant=batch_invariant
        )
        if large_batch_kernel is not None:
            large_batch_kernel(x, w13, w2, topk_ids, expert_start, output=None)


def _bf16_routes_moe_apply(
    x: torch.Tensor,
    w: torch.nn.Module,
    topk_ids: torch.Tensor | None,
    do_finalize: bool,
    deferred_out: torch.Tensor | None,
) -> tuple[torch.Tensor, None, None]:
    """Run a ``MoELayer``'s BF16 experts through :func:`bf16_moe_routes`.

    The shared body of the route-backed ``moe.apply`` kernels, which declare
    ``supports_finalize={False}``: they only return unfinalized routes.

    Args:
        x: Contiguous BF16 hidden states ``[tokens, hidden]``.
        w: The layer, holding local ``w13_weight`` ``[experts, 2I, hidden]``
            and ``w2_weight`` ``[experts, hidden, I]`` and its ``ep_rank`` and
            ``num_local_experts``.
        topk_ids: Global selected expert ids ``[tokens, topk]``.
        do_finalize: Must be false.
        deferred_out: Optional caller-owned destination, as ``output`` of
            :func:`bf16_moe_routes`.

    Returns:
        ``(route_outputs, None, None)``: unweighted routes ``[tokens * topk,
        hidden]`` in token order, rows of other ranks' experts zero, so no
        route map is needed.
    """
    if do_finalize:
        raise ValueError("BF16 route kernels return unfinalized routes only")
    if topk_ids is None:
        raise ValueError("BF16 route kernels require precomputed top-k ids")
    routes = bf16_moe_routes(
        x,
        w.w13_weight,
        w.w2_weight,
        topk_ids.contiguous(),
        w.ep_rank * w.num_local_experts,
        output=deferred_out,
        batch_invariant=False,
    )
    return routes.view(-1, x.shape[1]), None, None


def _bf16_routes_moe_warmup(plan: dict, w: torch.nn.Module) -> None:
    """Compile the route kernels behind :func:`_bf16_routes_moe_apply`."""
    bf16_moe_routes_warmup(
        w.w13_weight,
        w.w2_weight,
        w.top_k,
        w.ep_rank * w.num_local_experts,
        max_num_tokens=plan["warmup_max_num_tokens"],
        batch_invariant=False,
    )


def moe_plan(
    weight_dtype: str,
    input_dtype: torch.dtype = torch.bfloat16,
    activation: str | None = None,
    requires_deferred_finalize: bool = False,
    routing_mode: str | None = None,
    a2a_backend: str | None = None,
    ep_size: int | None = None,
    ispp: int | None = None,
    *,
    hidden: int | None,
    swiglu_form: str | None,
    activation_clamped: bool,
    expert_id_repeats: bool,
    num_experts: int | None = None,
    top_k: int | None = None,
    fp8_scale_block_shape: tuple[int, int] | None = None,
    internal_activation_dtype: str | None = None,
    expert_layout: str | None = None,
    with_bias: bool = False,
    process_group: object | None = None,
    deepep_mode: str | None = None,
    deepep_low_latency_max_num_tokens_per_gpu: int | None = None,
    persistent_max_num_tokens_per_gpu: int | None = None,
    fast_math: bool,
    combine_order: str,
    features: frozenset[str],
    solution: str | None = None,
    fp32_correction_bias: bool = False,
) -> dict:
    """Create a MoE execution plan.

    Args:
        weight_dtype: Logical MoE weight dtype. fp16, bf16, float16,
            bfloat16, and unquantized aliases map to unquant.
        input_dtype: Hidden-state dtype used for the apply-kernel signature.
        activation: Optional activation name required by the layer.
        requires_deferred_finalize: Require a kernel that can defer finalize.
            Otherwise the kernel must finalize, which excludes kernels
            declaring ``supports_finalize={False}``.
        routing_mode: Optional routing-mode requirement. "precomputed_topk"
            requires a kernel that consumes externally computed top-k ids and
            weights (for models whose routing function the fused kernels
            cannot reproduce); "kernel_routing" requires in-kernel routing
            from logits. None (default) leaves routing mode unconstrained.
        a2a_backend: Optional all-to-all backend. deepep selects the DeepEP
            solution when solution is not set.
        ep_size: Optional expert-parallel size. Values > 1 require EP support.
            The exact value is also passed as a selection trait when a kernel
            declares an ``ep_size`` constraint.
        ispp: Optional intermediate size per partition for alignment checks.
        hidden: MoE input width (hidden size) for alignment checks; kernels
            declare ``hidden`` / ``hidden_alignment`` traits the same way as
            ``ispp`` / ``ispp_alignment``. Required keyword: pass None only
            to leave the width unconstrained on purpose.
        swiglu_form: For SwiGLU layers, ``"standard"`` (silu(gate) * up with an
            optional clamp) or ``"generalized"`` (a sigmoid multiplier alpha or
            an up-branch offset beta). Kernels whose epilogue implements only
            the standard form declare ``swiglu_form={"standard"}``. Required
            keyword: None for activations other than SwiGLU.
        activation_clamped: True when the activation's output is bounded by
            the checkpoint (a SwiGLU clamp limit). Kernels whose FP8
            activation path relies on a fixed scale declare
            ``activation_clamped={True}`` so unbounded layers never select
            them. Required keyword.
        expert_id_repeats: True when the routing may hand a kernel the same
            expert id more than once for one token (zero-expert placeholders).
            Kernels whose permutation needs distinct ids per token declare
            ``expert_id_repeats={False}``. Required keyword.
        num_experts: Global expert count. None means unknown and excludes
            kernels restricted to a particular expert count.
        top_k: Number of selected experts per token. None means unknown and
            excludes kernels restricted to a particular route count.
        fp8_scale_block_shape: Optional FP8 block-scale shape requirement.
        internal_activation_dtype: Optional internal activation dtype requirement.
            "input" is a special value that uses the whatever dtype the input
            activations have. "mxfp4" requests dynamic MXFP4 activation
            quantization. Defaults to "input" if not set.
        expert_layout: Optional storage layout the selected kernel must read
            the routed-expert banks in (for example "gdot128" or "n16" for the
            gfx950 MXFP4 SiTU kernels). The selected kernel must declare it, or
            planning raises ValueError. None leaves the layout to selection,
            which keeps the default.
        with_bias: Whether the selected kernel must support expert bias tensors.
        process_group: Runtime-created process group for DeepEP or MegaMoE
            communication. Defaults to None for backends that do not use it.
        deepep_mode: Optional DeepEP mode for all-to-all plans: "low_latency"
            (decode-shaped batches only), "normal" (extend-shaped batches only),
            or "auto" to let each ``moe_apply`` pick through its ``low_latency``
            argument. Defaults to "auto".
        deepep_low_latency_max_num_tokens_per_gpu: Per-GPU token capacity the
            DeepEP low-latency buffer is sized for. Required whenever the mode
            can run the low-latency legs; batches above it must use normal mode.
        persistent_max_num_tokens_per_gpu: Optional fixed per-GPU capacity for
            implementations that own persistent communication buffers.
        fast_math: Whether the selected implementation may use fast math.
            Implementations without a fast-math path always compute precisely.
            Required keyword.
        combine_order: How a token's routed contributions meet across the MoE
            TP-EP group, one of ``COMBINE_ORDERS``. ``"rank"``: the kernel
            returns this rank's partial and the caller reduces. ``"slot"``: the
            kernel folds the top-k slots in fp32 slot order across the EP group
            through ``process_group`` and returns the complete output, which
            the caller must not reduce; it needs a kernel declaring the
            ``combine_order`` trait with ``"slot"`` and, for ``ep_size > 1``,
            the EP process group. Required keyword.
        features: Registered capabilities the apply kernel must declare, e.g.
            ``frozenset({"batch_invariant"})``, which plans the kernel once
            from static geometry (``KernelPlan``); empty for ordinary
            selection. Required keyword.
        solution: Optional kernel solution to force through normal selection.
            None leaves the concrete kernel choice to the registry.
        fp32_correction_bias: Whether routing must add the DeepSeekV3
            correction bias in FP32. A kernel that routes from logits is kept
            only if its ``_tokenspeed_fp32_correction_bias`` hook prepares
            such a router and returns True; otherwise the plan uses
            precomputed top-k, whose routers add the bias in FP32, and a
            "kernel_routing" requirement raises ValueError.

    The selected apply kernel owns plan metadata. A plan with support_routing
    false requires precomputed top-k ids and weights when calling moe_apply.
    Weight preprocessing is selected from the ordered candidates advertised by
    the selected apply kernel, then pinned by callable in the returned plan so load
    time does not rerun selection or conflict resolution. The plan carries
    ``combine_order`` and ``process_group`` for the apply kernel to read.
    Unquantized CUTLASS, CuTe DSL NVFP4 SiTU and CuTe DSL MXFP4 ClampedRelu2
    plans use fused expert reduction by default. Set
    ``plan["cutlass_fused_finalize"] = False`` before warmup to use a separate
    reduction instead of floating-point atomics.
    """
    weight_dtype = _normalize_weight_dtype(weight_dtype)
    _validate_a2a_backend(a2a_backend)
    _validate_routing_mode(routing_mode)
    _validate_deepep_mode(a2a_backend, deepep_mode)
    if combine_order not in COMBINE_ORDERS:
        raise ValueError(
            f"combine_order must be one of {list(COMBINE_ORDERS)}, got "
            f"{combine_order!r}"
        )
    if combine_order == "slot" and ep_size is not None and ep_size > 1:
        if process_group is None:
            raise ValueError(
                "combine_order='slot' with ep_size > 1 exchanges per-route "
                "outputs inside the apply kernel and needs the EP process group"
            )
    # DeepEP does not pin a solution: the ``supports_all_to_all_ep`` trait plus
    # ``weight_dtype`` already narrow the candidates to the apply kernels that
    # own the dispatch/combine legs (nvfp4 cutedsl, block-scale fp8 DeepGEMM).
    # Callers may still force one explicitly through ``solution``.

    traits = _build_traits(
        weight_dtype=weight_dtype,
        activation=activation,
        requires_deferred_finalize=requires_deferred_finalize,
        routing_mode=routing_mode,
        a2a_backend=a2a_backend,
        ep_size=ep_size,
        ispp=ispp,
        hidden=hidden,
        num_experts=num_experts,
        top_k=top_k,
        swiglu_form=swiglu_form,
        activation_clamped=activation_clamped,
        expert_id_repeats=expert_id_repeats,
        fp8_scale_block_shape=fp8_scale_block_shape,
        internal_activation_dtype=internal_activation_dtype,
        expert_layout=expert_layout,
        with_bias=with_bias,
        combine_order=combine_order,
    )
    if (
        weight_dtype == "fp8"
        and traits.get("fp8_scale_block_shape") == (1, 32)
        and current_platform().is_cdna4
    ):
        from tokenspeed_kernel.ops.moe.block_scaled import _validate_mxfp8_widths

        _validate_mxfp8_widths(("mxfp8", "mxfp8"), hidden, ispp)

    traits["persistent_workspace"] = persistent_max_num_tokens_per_gpu is not None
    traits["locality_domain_weights"] = solution == "flashinfer_dual_domain"

    kernel, apply_spec = _select_moe_apply(input_dtype, traits, solution, features)
    # A kernel that routes from logits keeps an FP32 correction bias only if
    # its hook says so; TokenSpeed's top-k routers always add it in FP32.
    fp32_bias_hook = getattr(kernel.impl, "_tokenspeed_fp32_correction_bias", None)
    if (
        fp32_correction_bias
        and routing_mode != "precomputed_topk"
        and "kernel_routing" in apply_spec.traits.get("routing_mode", frozenset())
        and not (fp32_bias_hook is not None and fp32_bias_hook())
    ):
        if routing_mode == "kernel_routing":
            raise ValueError(
                f"MoE kernel {apply_spec.name!r} cannot add the correction bias "
                "in FP32 while routing"
            )
        _log_fp32_correction_bias_fallback(apply_spec.name)
        routing_mode = traits["routing_mode"] = "precomputed_topk"
        kernel, apply_spec = _select_moe_apply(input_dtype, traits, solution, features)
    _validate_selected_deepep_mode(
        a2a_backend,
        deepep_mode,
        apply_spec.name,
        apply_spec.traits,
    )
    _validate_combine_order(combine_order, apply_spec.name, apply_spec.traits)
    if persistent_max_num_tokens_per_gpu is not None and True not in (
        apply_spec.traits.get("persistent_workspace", frozenset())
    ):
        raise ValueError(
            f"MoE kernel {apply_spec.name!r} does not support persistent workspace"
        )
    # Selection drops only kernels declaring another layout; one declaring none
    # still matches, so a requested layout is checked on the selected kernel.
    declared_layouts = apply_spec.traits.get("expert_layout", frozenset())
    if expert_layout is not None and expert_layout not in declared_layouts:
        raise ValueError(
            f"MoE kernel {apply_spec.name!r} does not read the requested "
            f"{expert_layout!r} expert layout"
        )

    routing_modes = apply_spec.traits.get("routing_mode", frozenset())
    # With an FP32 correction bias, precomputed top-k also means routing
    # outside a kernel that could route itself.
    support_routing = "kernel_routing" in routing_modes and not (
        fp32_correction_bias and routing_mode == "precomputed_topk"
    )
    supports_precomputed_topk = "precomputed_topk" in routing_modes
    supports_deferred_finalize = True in apply_spec.traits.get(
        "supports_deferred_finalize", frozenset({False})
    )
    deferred_output_is_token_order = True in apply_spec.traits.get(
        "deferred_output_is_token_order", frozenset({False})
    )
    # The kernel's own finalize sums each token's BF16 route outputs times
    # their weights in FP32 top-k slot order and rounds to BF16 once, so a
    # caller's finalize of its deferred routes with that arithmetic
    # (``moe_finalize_gate_add``) reproduces it bit for bit.
    deferred_finalize_is_slot_sum = True in apply_spec.traits.get(
        "deferred_finalize_is_slot_sum", frozenset({False})
    )
    supports_deferred_out = True in apply_spec.traits.get(
        "supports_deferred_out", frozenset({False})
    )
    supports_out = True in apply_spec.traits.get("supports_out", frozenset({False}))
    supports_out_addend = True in apply_spec.traits.get(
        "supports_out_addend", frozenset({False})
    )
    supports_defer_topk_reduce = True in apply_spec.traits.get(
        "supports_defer_topk_reduce", frozenset({False})
    )
    # The apply call keeps the rank waiting for its EP peers long enough that a
    # shared expert issued before it on another stream runs hidden, in captured
    # HIP graphs too.
    overlaps_shared_experts = True in apply_spec.traits.get(
        "overlaps_shared_experts", frozenset({False})
    )
    topk_weights_dtypes = apply_spec.traits.get(
        "topk_weights_dtype", frozenset({torch.float32})
    )
    if len(topk_weights_dtypes) != 1:
        raise ValueError(
            f"MoE kernel {apply_spec.name!r} must declare exactly one "
            "topk_weights_dtype"
        )
    topk_weights_dtype = next(iter(topk_weights_dtypes))
    if supports_deferred_finalize and topk_weights_dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError(
            f"MoE kernel {apply_spec.name!r} uses unsupported deferred-finalize "
            f"weight dtype {topk_weights_dtype}"
        )
    supports_prequantized_input = True in apply_spec.traits.get(
        "supports_prequantized_input", frozenset({False})
    )
    supports_fp8_per_tensor_input = True in apply_spec.traits.get(
        "supports_fp8_per_tensor_input", frozenset({False})
    )
    # The weight preprocessor returns PreparedExpertWeights for DWDP storage.
    supports_peer_weights = True in apply_spec.traits.get(
        "supports_peer_weights", frozenset({False})
    )
    # The rank's partial needs only its EP expert range and its MoE TP weight shard.
    supports_mixed_tp_ep = True in apply_spec.traits.get(
        "supports_mixed_tp_ep", frozenset({False})
    )
    sorted_route_rows = apply_spec.traits.get("sorted_route_rows", frozenset())
    sorted_route_block_sizes = apply_spec.traits.get(
        "sorted_route_block_size", frozenset()
    )
    if len(sorted_route_block_sizes) != (1 if sorted_route_rows else 0):
        raise ValueError(
            f"MoE kernel {apply_spec.name!r} must declare one "
            "sorted_route_block_size exactly when it declares sorted_route_rows"
        )
    return {
        "weight_dtype": weight_dtype,
        "activation": activation,
        "apply_kernel_name": apply_spec.name,
        "apply_kernel": kernel,
        "input_dtype": input_dtype,
        "features": features,
        "supports_valid_token_mask": "valid_token_mask" in apply_spec.features,
        "decode_low_latency_rows": (
            kernel.impl._tokenspeed_decode_low_latency_rows
            if "decode_low_latency" in apply_spec.features
            else None
        ),
        "routed_fp8_input_buffers": "routed_fp8_input_buffers" in apply_spec.features,
        "weight_preprocessor": apply_spec.weight_preprocessor,
        "prepare_input_buffers": getattr(
            kernel.impl, "_tokenspeed_prepare_input_buffers", None
        ),
        "prepare_mega_moe_inputs": getattr(
            kernel.impl, "_tokenspeed_prepare_mega_moe_inputs", None
        ),
        "can_split_expert_return": getattr(
            kernel.impl, "_tokenspeed_can_split_expert_return", None
        ),
        "warmup": getattr(kernel.impl, "_tokenspeed_warmup", None),
        "fuse_shared_expert": getattr(
            kernel.impl, "_tokenspeed_fuse_shared_expert", None
        ),
        # (plan, w, num_tokens, top_k) -> buffers a fused router fills for
        # the kernel's routing launch (``routing_prepared``), or None.
        "prepare_routing": getattr(kernel.impl, "_tokenspeed_prepare_routing", None),
        # (plan, w) -> the MoEInputQuantizer of w's input, or None.
        "quantize_input": getattr(kernel.impl, "_tokenspeed_quantize_input", None),
        # (plan, w, num_tokens) -> MegaMoEStagingBuffers its producers write
        # (``x_quantized``, ``routing_staged``), or None.
        "prepare_mega_moe_staging_buffers": getattr(
            kernel.impl, "_tokenspeed_prepare_mega_moe_staging_buffers", None
        ),
        "a2a_backend": a2a_backend,
        "process_group": process_group,
        "deepep_mode": deepep_mode or "auto",
        "deepep_low_latency_max_num_tokens_per_gpu": (
            deepep_low_latency_max_num_tokens_per_gpu
        ),
        "persistent_max_num_tokens_per_gpu": persistent_max_num_tokens_per_gpu,
        "fast_math": fast_math,
        "combine_order": combine_order,
        "cutlass_fused_finalize": True,
        "support_routing": support_routing,
        "supports_precomputed_topk": supports_precomputed_topk,
        "supports_deferred_finalize": supports_deferred_finalize,
        "deferred_output_is_token_order": deferred_output_is_token_order,
        "deferred_finalize_is_slot_sum": deferred_finalize_is_slot_sum,
        "supports_deferred_out": supports_deferred_out,
        "supports_out": supports_out,
        "supports_out_addend": supports_out_addend,
        "supports_defer_topk_reduce": supports_defer_topk_reduce,
        "overlaps_shared_experts": overlaps_shared_experts,
        "topk_weights_dtype": topk_weights_dtype,
        "supports_prequantized_input": supports_prequantized_input,
        # The fused router quantizes logical rows. A provider that pads hidden
        # width internally needs to quantize those padded rows itself.
        "linear_nvfp4_input": hidden is not None
        and any(
            hidden % alignment == 0
            for alignment in apply_spec.traits.get("linear_nvfp4_input_alignment", ())
        ),
        "supports_fp8_per_tensor_input": supports_fp8_per_tensor_input,
        "supports_peer_weights": supports_peer_weights,
        "supports_mixed_tp_ep": supports_mixed_tp_ep,
        "sorted_route_rows": sorted_route_rows,
        "sorted_route_block_size": next(iter(sorted_route_block_sizes), None),
        # All-to-all EP (DeepEP, Petit): each rank runs its own tokens'
        # routes, so routing may pick per-rank replicas. Otherwise every
        # rank routes every token and must agree on one replica per route.
        "supports_all_to_all_ep": traits["supports_all_to_all_ep"],
        "solution": apply_spec.solution,
        "internal_activation_dtype": internal_activation_dtype,
        "fp32_correction_bias": fp32_correction_bias,
    }


def require_ue8m0_expert_scales(w: torch.nn.Module) -> None:
    """Raise unless the experts' block scales are UE8M0 exponents in uint8.

    The kernel traits name the scale block shape only, so FP32 [1, 32] scales
    select the MXFP8 kernels too. These would read the floats as bytes.
    """
    for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
        dtype = getattr(w, name).dtype
        if dtype != torch.uint8:
            raise ValueError(f"MXFP8 experts need UE8M0 {name}, got {dtype}")


def moe_process_weights(
    plan: dict, w: torch.nn.Module, *, communication_initializer=None
):
    """Process loaded MoE weights and prepare persistent communication storage.

    Args:
        plan: Execution plan returned by moe_plan.
        w: Module containing loaded MoE weights. This module is mutated in
            place to prepare solution-specific layouts and scales. DeepEP
            modules must declare hidden_size (the unquantized input width)
            and num_experts (the global expert count).
        communication_initializer: Optional callback scheduler accepting a
            zero-argument initializer. A managed allocator may defer it until
            its weight region exits. None initializes immediately.

    Returns:
        The selected weight preprocessor's result, or None without one.
    """
    # Preserve input geometry before a kernel transforms its weight storage.
    # Every DeepEP backend reserves through this one lifecycle entry point.
    deepep_geometry = (
        (w.hidden_size, w.num_experts) if plan.get("a2a_backend") == "deepep" else None
    )
    preprocessor = plan.get("weight_preprocessor")
    result = None
    if preprocessor is not None:
        if not callable(preprocessor):
            raise RuntimeError(f"Weight preprocessor is not callable: {preprocessor!r}")
        result = preprocessor(plan=plan, w=w)
    if deepep_geometry is not None:
        # Keep the optional communication dependency out of non-DeepEP plans.
        from tokenspeed_kernel.ops.communication.deep_ep import prepare_deepep_buffer

        hidden_size, num_experts = deepep_geometry
        initialize = functools.partial(
            prepare_deepep_buffer,
            group=plan["process_group"],
            hidden_size=hidden_size,
            num_experts=num_experts,
            deepep_mode=plan["deepep_mode"],
            max_dispatch_tokens_per_rank=plan[
                "deepep_low_latency_max_num_tokens_per_gpu"
            ],
        )
        if communication_initializer is None:
            initialize()
        else:
            communication_initializer(initialize)
    return result


def moe_prepare_input_buffers(
    plan: dict, w: torch.nn.Module
) -> Callable[
    [int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
]:
    """Prepare the selected kernel's input storage and return its view factory.

    Args:
        plan: The selected MoE plan, including its EP process group.
        w: Processed expert weights used to prepare the runner.

    Returns:
        A callable taking live rows and the maximum rows over EP ranks. It
        returns activation, scale, expert-ID and route-weight buffer views.
        Call collectively before capture, in the runtime's workspace region.
    """
    return plan["prepare_input_buffers"](plan, w)


@dataclass(frozen=True)
class MegaMoEStagingBuffers:
    """A MegaMoE launch's symmetric-buffer inputs, written by their producers.

    Attributes:
        x: FP8 activation codes shaped ``[tokens, hidden]``.
        x_sf: Routed-expert group-32 UE8M0 scales packed four per int32,
            shaped ``[tokens, hidden // 128]``.
        shared_x_sf: Fused shared-expert scales in MN-major layout for
            ``shared_block_m``.
        shared_block_m: MegaMoE ``BLOCK_M`` tile size used for ``shared_x_sf``.
        topk_weights: FP32 routing weights shaped ``[tokens, top_k]``.
        topk_idx: INT64 routing expert IDs shaped ``[tokens, top_k]``.
    """

    x: torch.Tensor
    x_sf: torch.Tensor
    shared_x_sf: torch.Tensor
    shared_block_m: int
    topk_weights: torch.Tensor
    topk_idx: torch.Tensor

    @property
    def x_quantized(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The activation views, as ``moe_apply``'s ``x_quantized``."""
        return self.x, self.x_sf, self.shared_x_sf

    @property
    def routing_out(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The routing views, as ``moe_topk``'s ``out``."""
        return self.topk_weights, self.topk_idx


def moe_prepare_mega_moe_staging_buffers(
    plan: dict[str, Any], w: torch.nn.Module, num_tokens: int
) -> MegaMoEStagingBuffers | None:
    """The input views a MegaMoE launch of ``num_tokens`` rows reads, or None.

    Producers that write their outputs into these views (the shifted mHC
    join's FP8 codes, a fused router's top-k) save the kernel's input staging;
    ``moe_apply`` then takes ``x_quantized`` and ``routing_staged``.

    Args:
        plan: The selected MoE plan.
        w: Processed expert weights.
        num_tokens: This rank's rows of the launch.

    Returns:
        The views, or None when the kernel stages its inputs itself (no
        such buffers, or the batch does not fit them).
    """
    hook = plan.get("prepare_mega_moe_staging_buffers")
    if hook is None:
        return None
    return hook(plan, w, num_tokens)


from tokenspeed_kernel.thirdparty.cuda.mega_gate import MEGA_GATE_MIN_TOKENS


def mega_gate_warmup_token_counts(
    max_tokens: int,
    *,
    hidden: int,
    num_experts: int,
    num_sms: int,
    min_tokens: int = 1,
) -> list[int]:
    """Token counts that compile every fused BF16 MegaGate router configuration.

    See ``tokenspeed_kernel.thirdparty.cuda.mega_gate``. Launching the fused
    sqrt-softplus router once per count, before serving, keeps its JIT
    compilations out of serving.

    Args:
        max_tokens: Largest batch a forward can route.
        hidden: Router input width.
        num_experts: Routed expert count.
        num_sms: SM count of the router's device.
        min_tokens: Smallest batch count to warm (inclusive, >= 1).

    Returns:
        Ascending token counts, one per kernel configuration.
    """
    from tokenspeed_kernel.thirdparty.cuda.mega_gate import (
        mega_gate_warmup_token_counts as _token_counts,
    )

    return list(
        _token_counts(
            max_tokens,
            hidden=hidden,
            num_experts=num_experts,
            num_sms=num_sms,
            min_tokens=min_tokens,
        )
    )


def moe_warmup(plan: dict, w: torch.nn.Module, *, max_num_tokens: int) -> None:
    """Warm ``plan``'s selected backend using ``w``'s processed expert weights.

    ``max_num_tokens`` bounds global routing rows. Plans without a warmup
    callback need no work; this function returns nothing.
    """
    warmup = plan.get("warmup")
    if warmup is not None:
        warmup({**plan, "warmup_max_num_tokens": max_num_tokens}, w)


def moe_apply(
    plan: dict,
    x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    w: torch.nn.Module,
    # top-k routing inputs
    router_logits: torch.Tensor | None,
    # top-k routing results
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    # token length
    num_tokens_global: int | None = None,
    max_num_tokens_per_gpu: int | None = None,
    do_finalize: bool = True,
    # all-to-all EP
    low_latency: bool | None = None,
    overlap_fn: Callable[[], None] | None = None,
    shared_input: torch.Tensor | None = None,
    shared_weight: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
    x_quantized: tuple[torch.Tensor, ...] | None = None,
    routing_prepared: object | None = None,
    deferred_out: torch.Tensor | None = None,
    valid_token_mask: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    defer_topk_reduce: bool = False,
    out_addend: Callable[[torch.Tensor | None], torch.Tensor] | None = None,
    *,
    routing_staged: bool,
):
    """Apply a planned MoE kernel.

    Args:
        plan: Execution plan returned by moe_plan.
        x: Hidden states with shape [tokens, hidden_size], or a
            (packed_fp4, block_scales) pair for a kernel supporting prequantized
            input. Packed data is uint8 [tokens, hidden_size // 2]; scales are
            linear uint8/float8 [tokens, hidden_size // 16] for NVFP4 or
            CDNA4-swizzled E8M0 bytes for the gfx950 MXFP4 kernel.
        w: Module containing processed MoE weights.
        router_logits: Router logits with shape [tokens, num_experts], or None
            for a precomputed-TopK kernel that consumes only IDs and weights.
        topk_weights: Optional precomputed expert weights with shape
            [tokens, top_k]. Required when plan support_routing is false.
        topk_ids: Optional precomputed expert ids with shape [tokens, top_k].
            Required when plan support_routing is false.
        num_tokens_global: Optional global token count for distributed MoE.
        max_num_tokens_per_gpu: Optional per-GPU token capacity hint.
        do_finalize: Whether the kernel must produce the finalized output.
        low_latency: Only forwarded to all-to-all EP plans, and only meaningful
            when the plan mode is "auto": True selects the latency-optimized
            dispatch/combine legs (decode-shaped batches), False the
            throughput-optimized ones (extend-shaped batches). Every rank of the
            EP group must pass the same value, since the two legs are different
            collectives.
        overlap_fn: Only forwarded to all-to-all EP plans. Work queued here runs
            inside the dispatch window (tokens sent, not yet awaited), so it
            overlaps the transfer. It must not read the dispatch result or write
            ``x``.
        shared_input: Optional activated shared-expert input with shape
            [tokens, shared_size]. Must be provided together with
            ``shared_weight`` and ``shared_out`` to request a joint routed/shared
            projection from kernels that support it.
        shared_weight: Optional shared-expert down-projection weight with shape
            [output_size, shared_size]. Must be provided together with
            ``shared_input`` and ``shared_out``.
        shared_out: Optional destination for the shared-expert down projection
            with shape [tokens, output_size]. Must be provided together with
            ``shared_input`` and ``shared_weight``.
        valid_token_mask: Optional boolean live-row mask. The selected kernel
            must declare this feature; shape/device mismatches are rejected.
        x_quantized: Optional ``x`` already quantized in the kernel's
            activation format, so the kernel skips its own quantize. Only
            forwarded when given; kernels that cannot consume it reject it.
            DeepGEMM MegaMoE takes ``MegaMoEStagingBuffers.x_quantized``.
        routing_prepared: Routing metadata for the selected apply kernel.
            MegaMoE accepts (EplbDispatch, live_rows) with logical top-k IDs.
            The split NVFP4 kernel accepts metadata filled by top-k.
        routing_staged: Whether ``topk_weights`` and ``topk_ids`` are the
            ``MegaMoEStagingBuffers`` routing views a fused router filled, so
            the kernel skips its routing staging. Requires ``x_quantized``
            when True; plans without staging buffers reject ``True``.
        deferred_out: Optional caller-owned route destination for
            ``do_finalize=False``; requires ``supports_deferred_out``.
        out: Optional caller-owned destination for the finalized rows;
            requires ``supports_out``. The kernel writes into it when its
            shape and layout fit and otherwise returns its own tensor.
        defer_topk_reduce: Return the ``[tokens * top_k, hidden]`` top-k slot
            rows for the caller to reduce instead of the finalized rows;
            requires ``supports_defer_topk_reduce``.
        out_addend: Optional producer of rows added to the finalized output;
            requires ``out`` and ``supports_out_addend``. The kernel calls
            it once, launching its work on the current stream: with ``out``
            it must leave the addend in ``out`` before the kernel adds onto
            it; with None it returns the addend.

    Solutions may use precomputed top-k tensors or route from logits directly.
    """
    if deferred_out is not None and (do_finalize or not plan["supports_deferred_out"]):
        raise ValueError("selected MoE plan cannot write the supplied deferred output")
    if out is not None and (not do_finalize or not plan["supports_out"]):
        raise ValueError("selected MoE plan cannot write the supplied output")
    if defer_topk_reduce and not plan["supports_defer_topk_reduce"]:
        raise ValueError("selected MoE plan cannot leave top-k slot rows")
    if out_addend is not None and (out is None or not plan["supports_out_addend"]):
        raise ValueError("selected MoE plan cannot add the supplied addend")
    data = x[0] if isinstance(x, tuple) else x
    if valid_token_mask is not None:
        if not plan["supports_valid_token_mask"]:
            raise ValueError("Selected MoE kernel cannot consume a live-row mask")
        if (
            valid_token_mask.dtype != torch.bool
            or valid_token_mask.shape != data.shape[:1]
            or valid_token_mask.device != data.device
        ):
            raise ValueError("MoE live-row mask must match its input rows")
    kernel = plan["apply_kernel"]
    if "batch_invariant" in plan["features"] and data.dtype != plan["input_dtype"]:
        raise ValueError(
            "Batch-invariant MoE input dtype differs from its initialization plan"
        )
    # Only the all-to-all EP kernels own dispatch/combine legs, so the mode
    # decision stays off the signature every other apply kernel implements.
    a2a_kwargs = (
        {"low_latency": low_latency, "overlap_fn": overlap_fn}
        if _uses_all_to_all_ep(plan.get("a2a_backend"))
        else {}
    )
    if plan.get("decode_low_latency_rows") is not None:
        a2a_kwargs["low_latency"] = low_latency
    shared_tensors = (shared_input, shared_weight, shared_out)
    if any(value is not None for value in shared_tensors) and not all(
        value is not None for value in shared_tensors
    ):
        raise ValueError("joint shared projection requires input, weight, and output")
    shared_kwargs = (
        {
            "shared_input": shared_input,
            "shared_weight": shared_weight,
            "shared_out": shared_out,
        }
        if all(value is not None for value in shared_tensors)
        else {}
    )
    # Kernels that cannot consume a pre-quantized activation never see the argument.
    quantized_kwargs = {"x_quantized": x_quantized} if x_quantized is not None else {}
    if routing_prepared is not None:
        quantized_kwargs["routing_prepared"] = routing_prepared
    if plan.get("prepare_mega_moe_staging_buffers") is not None or plan.get(
        "routed_fp8_input_buffers", False
    ):
        quantized_kwargs["routing_staged"] = routing_staged
    elif routing_staged:
        raise ValueError("selected MoE plan cannot consume staged routing")
    output_kwargs = {"deferred_out": deferred_out} if deferred_out is not None else {}
    if valid_token_mask is not None:
        output_kwargs["valid_token_mask"] = valid_token_mask
    if out is not None:
        output_kwargs["out"] = out
    if out_addend is not None:
        output_kwargs["out_addend"] = out_addend
    if defer_topk_reduce:
        output_kwargs["defer_topk_reduce"] = True
    return kernel(
        plan=plan,
        x=x,
        w=w,
        router_logits=router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_tokens_global=num_tokens_global,
        max_num_tokens_per_gpu=max_num_tokens_per_gpu,
        do_finalize=do_finalize,
        enable_pdl=pdl_enabled(),
        **a2a_kwargs,
        **shared_kwargs,
        **quantized_kwargs,
        **output_kwargs,
    )


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.moe.cuda  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.cute_dsl  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.deep_ep  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.deep_gemm  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.flashinfer  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.flashinfer_cake  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.flashinfer_cute_fc1  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.flashinfer_cutedsl  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.marlin  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.native  # noqa: E402,F401
import tokenspeed_kernel.ops.moe.triton  # noqa: E402,F401

if current_platform().is_nvidia:
    import tokenspeed_kernel.ops.moe.block_scaled  # noqa: E402,F401
from tokenspeed_kernel.ops.moe.native import (
    torch_softmax_topk,
    torch_softmax_bias_topk,
)  # noqa: E402

# isort: on
