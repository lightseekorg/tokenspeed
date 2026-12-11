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

import logging
import os
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.moe import (
    EplbDispatch,
    ExpertDispatch,
    MegaMoEStagingBuffers,
    require_ue8m0_expert_scales,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
    prepare_cuda_toolkit_env,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

platform = current_platform()
logger = logging.getLogger(__name__)


# ===-----------------------------------------------------------------------===#
# MXFP4 and MXFP8 MegaMoE (NVIDIA Blackwell)
# ===-----------------------------------------------------------------------===#


# DeepGEMM implementation of the DeepSeek V4/V4.1 MegaMoE boundary.

_HAS_DEEP_GEMM = platform.is_blackwell and has_optional_package("deep_gemm")
_HAS_MEGA_GATE = False

if _HAS_DEEP_GEMM:
    prepare_cuda_toolkit_env()
    from deep_gemm import (
        fp8_fp4_mega_moe,
        get_block_m_for_mega_moe,
        get_pdl,
        get_symm_buffer_for_mega_moe,
        set_pdl,
    )
    from tokenspeed_kernel.ops.moe._deep_gemm.mega_moe_stage import (
        stage_mega_moe_routing_inputs,
        stage_mxfp4_mega_moe_inputs,
    )
    from tokenspeed_kernel.thirdparty.cuda.mega_gate import (
        MEGA_GATE_MAX_TOKENS,
        MEGA_GATE_MIN_TOKENS,
        bf16_mega_gate,
        is_bf16_mega_gate_available,
    )

    _HAS_MEGA_GATE = is_bf16_mega_gate_available()


_MXFP4_BLOCK_SIZE = 32
_DISABLE_WARMUP_ENV = "TOKENSPEED_DISABLE_MEGA_MOE_WARMUP"
# The (live, padded) request counts of the forward being run; see
# mega_moe_live_requests.
_live_requests: torch.Tensor | None = None
_symm_buffer_cache: dict[tuple[int, int, int, int, int, int, int, int, str], object] = (
    {}
)
_warmed_configs: set[
    tuple[
        int,
        torch.device,
        int,
        int,
        int,
        int,
        int,
        int,
        float | None,
        bool,
        str,
        tuple[int, int, bool] | None,
    ]
] = set()


@dataclass(frozen=True)
class _DeepGemmMegaMoEState:
    l1_weights: tuple[torch.Tensor, torch.Tensor]
    l2_weights: tuple[torch.Tensor, torch.Tensor]
    device: torch.device
    # One MXFP8 shared expert run inside the launch, or None.
    shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None
    shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None

    @property
    def num_shared_experts(self) -> int:
        return 0 if self.shared_l1_weights is None else 1

    @property
    def mma_type(self) -> str:
        return (
            "fp8xfp8" if self.l1_weights[0].dtype == torch.float8_e4m3fn else "fp8xfp4"
        )


def _expected_shapes(
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    return (
        (num_local_experts, 2 * intermediate_size, hidden_size // 2),
        (
            num_local_experts,
            2 * intermediate_size,
            hidden_size // _MXFP4_BLOCK_SIZE,
        ),
        (num_local_experts, hidden_size, intermediate_size // 2),
        (
            num_local_experts,
            hidden_size,
            intermediate_size // _MXFP4_BLOCK_SIZE,
        ),
    )


def _interleave_gate_up_(weight: torch.Tensor, granularity: int) -> torch.Tensor:
    """Interleave gate/up blocks in place with one-expert scratch space."""
    squeeze_group_dim = weight.ndim == 2
    if squeeze_group_dim:
        weight = weight.unsqueeze(0)
    groups, rows, *rest = weight.shape
    half = rows // 2
    blocks = half // granularity
    for group in range(groups):
        source = weight[group].clone().view(2, blocks, granularity, *rest)
        weight[group].view(blocks, 2, granularity, *rest).copy_(source.transpose(0, 1))
    return weight.squeeze(0) if squeeze_group_dim else weight


def _pack_ue8m0_scale_(scale: torch.Tensor) -> torch.Tensor:
    """Pack UE8M0 bytes into DeepGEMM's layout with one-expert scratch."""
    squeeze_group_dim = scale.ndim == 2
    if squeeze_group_dim:
        scale = scale.unsqueeze(0)
    groups, rows, columns = scale.shape
    if columns % 4:
        raise ValueError("MegaMoE UE8M0 scale columns must be divisible by four")
    packed_columns = columns // 4
    for group in range(groups):
        source = scale[group].clone().view(rows, packed_columns, 4)
        scale[group].view(packed_columns, rows, 4).copy_(source.permute(1, 0, 2))
    packed = scale.view(torch.int32)
    output = torch.as_strided(
        packed,
        size=(groups, rows, packed_columns),
        stride=(rows * packed_columns, 1, rows),
    )
    return output.squeeze(0) if squeeze_group_dim else output


def _reorder_scale_rows_(
    scale: torch.Tensor, interleave_gate_up: bool, granularity: int
) -> torch.Tensor:
    """Apply MegaMoE gate/up and UTCCP row permutations in place."""
    grouped = scale if scale.ndim == 3 else scale.unsqueeze(0)
    groups, rows, packed_columns = grouped.shape
    if rows % 128:
        raise ValueError("MegaMoE scale rows must be divisible by 128")
    for group in range(groups):
        source = grouped[group].contiguous()
        if interleave_gate_up:
            half = rows // 2
            blocks = half // granularity
            source = source.view(2, blocks, granularity, packed_columns)
            source = source.transpose(0, 1).reshape(rows, packed_columns)
        source = source.view(-1, 4, 32, packed_columns)
        source = source.transpose(1, 2).reshape(rows, packed_columns)
        grouped[group].copy_(source)
    return scale


def deep_gemm_mxfp4_mega_moe_process_weights(
    plan: dict,
    w: torch.nn.Module,
) -> object:
    if w.tp_size != 1:
        raise ValueError("DeepGEMM MXFP4 MegaMoE requires MoE TP=1")
    w13_weight = w.w13_weight.data
    w13_weight_scale = w.w13_weight_scale.data
    w2_weight = w.w2_weight.data
    w2_weight_scale = w.w2_weight_scale.data
    num_local_experts = w.num_local_experts
    hidden_size = w.hidden_size
    intermediate_size = w.intermediate_size
    max_num_tokens = plan.get("persistent_max_num_tokens_per_gpu")
    if max_num_tokens is None or max_num_tokens <= 0:
        raise ValueError("DeepGEMM MegaMoE requires persistent_max_num_tokens_per_gpu")
    if w.top_k > w.num_experts:
        raise ValueError("top_k cannot exceed num_experts")
    tensors = (w13_weight, w13_weight_scale, w2_weight, w2_weight_scale)
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    expected_shapes = _expected_shapes(
        num_local_experts, hidden_size, intermediate_size
    )
    for name, tensor, expected_shape in zip(names, tensors, expected_shapes):
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"MegaMoE {name} shape mismatch: expected {expected_shape}, "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.device.type != "cuda":
            raise ValueError(f"MegaMoE {name} must be loaded on CUDA")
        if tensor.device != w13_weight.device:
            raise ValueError("MegaMoE checkpoint tensors must be on the same device")
    if w13_weight.dtype != torch.uint8 or w2_weight.dtype != torch.uint8:
        raise ValueError("MegaMoE packed checkpoint weights must have dtype uint8")

    return _prepare_mega_moe_weights(
        w,
        w13_weight.view(torch.int8),
        w13_weight_scale,
        w2_weight.view(torch.int8),
        w2_weight_scale,
    )


def deep_gemm_mxfp8_mega_moe_process_weights(
    plan: dict, w: torch.nn.Module
) -> _DeepGemmMegaMoEState:
    if w.tp_size != 1:
        raise ValueError("DeepGEMM MXFP8 MegaMoE requires MoE TP=1")
    require_ue8m0_expert_scales(w)
    return _prepare_mega_moe_weights(
        w,
        w.w13_weight.data,
        w.w13_weight_scale_inv.data,
        w.w2_weight.data,
        w.w2_weight_scale_inv.data,
    )


def _prepare_mega_moe_weights(
    w: torch.nn.Module,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> _DeepGemmMegaMoEState:
    w13_weight = _interleave_gate_up_(w13_weight.view(torch.int8), 8).view(
        w13_weight.dtype
    )
    w13_scale = _pack_ue8m0_scale_(w13_weight_scale)
    w13_scale = _reorder_scale_rows_(w13_scale, True, 8)
    w2_scale = _pack_ue8m0_scale_(w2_weight_scale)
    w2_scale = _reorder_scale_rows_(w2_scale, False, 8)

    state = _DeepGemmMegaMoEState(
        l1_weights=(w13_weight, w13_scale),
        l2_weights=(w2_weight, w2_scale),
        device=w13_weight.device,
        shared_l1_weights=None,
        shared_l2_weights=None,
    )
    w._moe_backend_state = state
    return state


def fuse_deep_gemm_mxfp4_mega_moe_shared_expert(
    plan: dict,
    w: torch.nn.Module,
    gate_up_weight: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
) -> bool:
    """Run one MXFP8 shared expert inside each MegaMoE launch.

    The shared expert must have the routed experts' intermediate size. Its
    tensors are re-laid out in place for DeepGEMM, so the caller stops running
    the shared expert itself; the routed output then includes it.

    Args:
        plan: The layer's MegaMoE plan.
        w: The MoE layer, with its routed weights already processed.
        gate_up_weight: E4M3 ``[2 * intermediate, hidden]``, gate rows first.
        gate_up_scale: UE8M0 bytes ``[2 * intermediate, hidden // 32]``.
        down_weight: E4M3 ``[hidden, intermediate]``.
        down_scale: UE8M0 bytes ``[hidden, intermediate // 32]``.

    Returns:
        True once fused; False, leaving every tensor untouched, when the
        shapes or dtypes do not fit one routed expert's MXFP8 layout.
    """
    state = w._moe_backend_state
    if not isinstance(state, _DeepGemmMegaMoEState):
        raise TypeError("invalid DeepGEMM MegaMoE state")
    if state.num_shared_experts:
        raise RuntimeError("MegaMoE already runs a shared expert")
    hidden, inter = w.hidden_size, w.intermediate_size
    expected = (
        (gate_up_weight, (2 * inter, hidden), torch.float8_e4m3fn),
        (gate_up_scale, (2 * inter, hidden // _MXFP4_BLOCK_SIZE), torch.uint8),
        (down_weight, (hidden, inter), torch.float8_e4m3fn),
        (down_scale, (hidden, inter // _MXFP4_BLOCK_SIZE), torch.uint8),
    )
    if any(
        tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.device != state.device
        or not tensor.is_contiguous()
        for tensor, shape, dtype in expected
    ):
        return False
    l1_weight = _interleave_gate_up_(gate_up_weight.view(torch.int8), 8)
    l1_scale = _reorder_scale_rows_(_pack_ue8m0_scale_(gate_up_scale), True, 8)
    l2_scale = _reorder_scale_rows_(_pack_ue8m0_scale_(down_scale), False, 8)
    w._moe_backend_state = replace(
        state,
        shared_l1_weights=(l1_weight.view(torch.float8_e4m3fn), l1_scale),
        shared_l2_weights=(down_weight, l2_scale),
    )
    return True


def current_mega_moe_live_requests() -> torch.Tensor | None:
    """Return the shared request pair, or None before its runtime owner exists."""
    return _live_requests


def mega_moe_live_requests(device: torch.device | str) -> torch.Tensor:
    """Return the int32 (live, padded) device pair every MegaMoE staging reads.

    Created as (1, 1) on first use and shared by every caller, so it keeps its
    address for captured graphs. A runner that replays decode graphs at padded
    batch sizes writes the replay's live and padded request counts before the
    replay and (1, 1) after it: MegaMoE then routes only the first
    ``num_tokens * live // padded`` rows, and filler rows reach no routed
    expert. One request ratio serves forwards with different rows per
    request, such as the DeepSeek V4.1 target's and its DSpark drafter's.

    The ratio is right only when each rank's MegaMoE input is its
    attention-DP group's whole padded batch: request-major, with the same
    number of rows for every request and the filler requests last. Attention
    TP 1 and rows replicated over attention TP (attention TP == MoE TP x EP)
    give that layout; they are the only layouts DeepSeek V4.1 admits with
    MegaMoE. A reduce-scatter shard of the batch does not: the live rows fall
    unevenly across the shards. Under such a layout (Qwen3.5's DP4/TP2/EP8)
    the runner leaves the pair at (1, 1), so every row is routed.

    Args:
        device: The device the pair is created on by the first call; later
            calls return the existing pair.

    Returns:
        The shared ``[2]`` int32 tensor ``(live, padded)``.
    """
    global _live_requests
    if _live_requests is None:
        _live_requests = torch.ones(2, dtype=torch.int32, device=device)
    return _live_requests


def _resolve_process_group(process_group: object | None) -> object:
    if process_group is not None:
        return process_group
    if not dist.is_initialized():
        raise RuntimeError(
            "DeepGEMM MegaMoE requires an initialized process group or an "
            "explicit process_group in moe_plan"
        )
    return dist.group.WORLD


def _get_symm_buffer(
    *,
    state: _DeepGemmMegaMoEState,
    process_group: object | None,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    max_num_tokens: int,
) -> object:
    group = _resolve_process_group(process_group)
    device_index = (
        state.device.index
        if state.device.index is not None
        else torch.cuda.current_device()
    )
    key = (
        id(group),
        device_index,
        num_experts,
        max_num_tokens,
        top_k,
        hidden_size,
        intermediate_size,
        state.num_shared_experts,
        state.mma_type,
    )
    buffer = _symm_buffer_cache.get(key)
    if buffer is None:
        buffer = get_symm_buffer_for_mega_moe(
            group,
            num_experts,
            max_num_tokens,
            top_k,
            hidden_size,
            intermediate_size,
            num_shared_experts=state.num_shared_experts,
            mma_type=state.mma_type,
        )
        _symm_buffer_cache[key] = buffer
    return buffer


def mega_moe_warmup_token_counts(max_tokens: int) -> list[int]:
    """Return token counts covering DeepGEMM tiles up to ``max_tokens``."""
    dense = min(max_tokens, 2048)
    values: set[int] = set(range(1, dense + 1))
    values.update(range(dense, max_tokens + 1, 16))
    values.add(max_tokens)
    return sorted(values)


def _check_staged_activations(
    symm_buffer: object,
    num_tokens: int,
    hidden_size: int,
    x_quantized: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Require ``x_quantized`` to be the symmetric buffer's input views."""
    if len(x_quantized) != 3:
        raise ValueError(
            "DeepGEMM MegaMoE x_quantized must be (x_fp8, x_sf, shared_x_sf)"
        )
    x_fp8, x_sf, shared_x_sf = x_quantized
    expected = (
        (x_fp8, symm_buffer.x, (num_tokens, hidden_size), torch.float8_e4m3fn),
        (x_sf, symm_buffer.x_sf, (num_tokens, hidden_size // 128), torch.int32),
        (
            shared_x_sf,
            symm_buffer.shared_l1_acts_sf,
            (num_tokens, hidden_size // 128),
            torch.int32,
        ),
    )
    for view, buffer, shape, dtype in expected:
        if (
            view.data_ptr() != buffer.data_ptr()
            or tuple(view.shape) != shape
            or view.stride() != buffer.stride()
            or view.dtype != dtype
        ):
            raise ValueError(
                "DeepGEMM MegaMoE x_quantized must be the symmetric buffer's "
                "activation and scale views"
            )


def _check_staged_routing(
    symm_buffer: object, topk_weights: torch.Tensor, topk_ids: torch.Tensor
) -> None:
    """Require the routing to be the symmetric buffer's routing views."""
    for view, buffer, dtype in (
        (topk_weights, symm_buffer.topk_weights, torch.float32),
        (topk_ids, symm_buffer.topk_idx, torch.int64),
    ):
        if (
            view.data_ptr() != buffer.data_ptr()
            or view.stride() != buffer.stride()
            or view.dtype != dtype
        ):
            raise ValueError(
                "Staged DeepGEMM MegaMoE routing must be the symmetric buffer's "
                "topk_weights and topk_idx views"
            )


def _run_mega_moe(
    state: _DeepGemmMegaMoEState,
    symm_buffer: object,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    activation_clamp: float | None,
    fast_math: bool,
    routing_prepared: tuple[EplbDispatch, torch.Tensor] | None,
    *,
    x_quantized: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    routing_staged: bool,
) -> None:
    """Stage ``x`` and its routing into the symmetric buffer and launch.

    ``x_quantized`` holds the buffer's input views a producer already wrote
    for ``x`` (``moe_prepare_mega_moe_staging_buffers``); then only the
    routing is staged, or nothing when ``routing_staged`` says the router
    wrote ``topk_weights`` and ``topk_ids`` as the buffer's routing views.
    """
    num_tokens = x.shape[0]
    if routing_staged and (x_quantized is None or routing_prepared is not None):
        raise ValueError(
            "Staged MegaMoE routing needs staged activations and no EPLB mapping"
        )
    shared_x_sf = shared_block_m = None
    shared_kwargs = {}
    if state.num_shared_experts:
        # The shared expert's scale rows follow the BLOCK_M MegaMoE picks for
        # this token count.
        shared_x_sf = symm_buffer.shared_l1_acts_sf
        shared_block_m = get_block_m_for_mega_moe(
            symm_buffer.group.size(),
            symm_buffer.num_experts,
            symm_buffer.num_max_tokens_per_rank,
            num_tokens,
            symm_buffer.num_topk,
            symm_buffer.mma_type,
        )
        shared_kwargs = {
            "shared_l1_weights": state.shared_l1_weights,
            "shared_l2_weights": state.shared_l2_weights,
        }
    # Every launch reads the pair, so warmup compiles the variant that
    # captured graphs replay.
    live_requests = mega_moe_live_requests(x.device)
    if x_quantized is None:
        stage_mxfp4_mega_moe_inputs(
            x,
            topk_weights,
            topk_ids,
            symm_buffer.x[:num_tokens],
            symm_buffer.x_sf[:num_tokens],
            symm_buffer.topk_idx[:num_tokens],
            symm_buffer.topk_weights[:num_tokens],
            shared_x_sf,
            shared_block_m,
            live_requests,
            routing_prepared,
        )
    else:
        if shared_x_sf is None:
            raise ValueError(
                "Staged MegaMoE activations need a fused shared expert's scales"
            )
        _check_staged_activations(symm_buffer, num_tokens, x.shape[1], x_quantized)
        if routing_staged:
            _check_staged_routing(symm_buffer, topk_weights, topk_ids)
        else:
            stage_mega_moe_routing_inputs(
                topk_weights,
                topk_ids,
                symm_buffer.topk_idx[:num_tokens],
                symm_buffer.topk_weights[:num_tokens],
                live_requests,
                routing_prepared,
            )
    fp8_fp4_mega_moe(
        output,
        state.l1_weights,
        state.l2_weights,
        symm_buffer,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        **shared_kwargs,
    )


def _warmup_mega_moe_jit(
    *,
    state: _DeepGemmMegaMoEState,
    num_routing_experts: int,
    max_num_tokens: int,
    top_k: int,
    hidden_size: int,
    symm_buffer: object,
    activation_clamp: float | None,
    fast_math: bool,
    routing_prepared: tuple[EplbDispatch, torch.Tensor] | None,
) -> None:
    """Pre-compile MegaMoE kernel tiles using the initialized model state."""
    token_counts = mega_moe_warmup_token_counts(max_num_tokens)
    logger.info(
        f"Warming up mega_moe JIT: {len(token_counts):d} token counts up to "
        f"{max_num_tokens:d}",
    )

    for num_tokens in token_counts:
        hidden_states = torch.randn(
            num_tokens,
            hidden_size,
            dtype=torch.bfloat16,
            device=state.device,
        )
        topk_ids = torch.randint(
            0,
            num_routing_experts,
            (num_tokens, top_k),
            dtype=torch.int32,
            device=state.device,
        )
        topk_weights = torch.full(
            (num_tokens, top_k),
            1.0 / top_k,
            dtype=torch.float32,
            device=state.device,
        )
        # Staging through the runtime kernel also compiles each of its tile
        # sizes before serving.
        _run_mega_moe(
            state,
            symm_buffer,
            hidden_states,
            topk_weights,
            topk_ids,
            torch.empty_like(hidden_states),
            activation_clamp,
            fast_math,
            routing_prepared,
            x_quantized=None,
            routing_staged=False,
        )
        if state.num_shared_experts:
            # Eager batches whose producer staged the activations stage only
            # their routing; compile that variant's tile sizes too.
            stage_mega_moe_routing_inputs(
                topk_weights,
                topk_ids,
                symm_buffer.topk_idx[:num_tokens],
                symm_buffer.topk_weights[:num_tokens],
                mega_moe_live_requests(state.device),
                routing_prepared,
            )

    torch.cuda.synchronize()


def warmup_deep_gemm_mega_moe(
    plan: dict, w: torch.nn.Module, *, eplb_dispatch: EplbDispatch | None = None
) -> None:
    if get_pdl() != pdl_enabled():
        set_pdl(pdl_enabled())
    if os.environ.get(_DISABLE_WARMUP_ENV) == "1":
        return
    state = w._moe_backend_state
    if not isinstance(state, _DeepGemmMegaMoEState):
        raise TypeError("invalid DeepGEMM MegaMoE state")
    process_group = plan.get("process_group")
    num_experts = w.num_experts
    top_k = w.top_k
    hidden_size = w.hidden_size
    intermediate_size = w.intermediate_size
    max_num_tokens = plan["persistent_max_num_tokens_per_gpu"]
    activation_clamp = None if w.swiglu_arg is None else w.swiglu_arg.limit
    fast_math = plan["fast_math"]
    group = _resolve_process_group(process_group)
    num_routing_experts = num_experts
    eplb_key = None
    if eplb_dispatch is not None:
        num_routing_experts = eplb_dispatch.replicas.shape[0]
        eplb_key = (
            num_routing_experts,
            eplb_dispatch.replicas.stride(0),
            eplb_dispatch.recording_enabled is not None,
        )
    warmup_key = (
        id(group),
        state.device,
        num_experts,
        max_num_tokens,
        top_k,
        hidden_size,
        intermediate_size,
        state.num_shared_experts,
        activation_clamp,
        fast_math,
        state.mma_type,
        eplb_key,
    )
    if warmup_key in _warmed_configs:
        return
    if dist.is_initialized():
        dist.barrier(group=group)
    symm_buffer = _get_symm_buffer(
        state=state,
        process_group=group,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        max_num_tokens=max_num_tokens,
    )
    routing_prepared = None
    if eplb_dispatch is not None:
        # The serving mask is reserved later. Exclude synthetic routes from the sample.
        record_rows = torch.zeros(max_num_tokens, dtype=torch.bool, device=state.device)
        routing_prepared = (eplb_dispatch, record_rows)
    _warmup_mega_moe_jit(
        state=state,
        num_routing_experts=num_routing_experts,
        max_num_tokens=max_num_tokens,
        top_k=top_k,
        hidden_size=hidden_size,
        symm_buffer=symm_buffer,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        routing_prepared=routing_prepared,
    )
    _warmed_configs.add(warmup_key)


def _register_mega_moe(name, weight_dtype, tensor_core, preprocessor, **traits):
    return register_kernel(
        "moe",
        "apply",
        name=name,
        solution="mega_moe",
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 9),
            required_features=frozenset({tensor_core}),
        ),
        signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
        traits={
            "weight_dtype": frozenset({weight_dtype}),
            "activation": frozenset({"silu", "swiglu"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "persistent_workspace": frozenset({True}),
            "ispp_alignment": frozenset({128}),
            "hidden_alignment": frozenset({128}),
            "swiglu_form": frozenset({"standard"}),
            "activation_clamped": frozenset({False, True}),
            "internal_activation_dtype": frozenset({"input"}),
            "supports_bias": frozenset({False}),
            **traits,
        },
        priority=Priority.SPECIALIZED,
        weight_preprocessor=preprocessor,
    )


if _HAS_DEEP_GEMM:

    def _deep_gemm_mega_moe_apply(
        plan: dict,
        x: torch.Tensor,
        w: torch.nn.Module,
        router_logits: torch.Tensor | None,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_tokens_global: int | None,
        max_num_tokens_per_gpu: int | None,
        do_finalize: bool,
        enable_pdl: bool,
        routing_prepared: tuple[EplbDispatch, torch.Tensor] | None = None,
        x_quantized: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        *,
        routing_staged: bool,
    ) -> torch.Tensor:
        """Run MegaMoE over ``x``'s precomputed routes.

        ``x_quantized`` and ``routing_staged`` declare inputs a producer wrote
        into the symmetric buffer's views (``_run_mega_moe``).
        """
        if not do_finalize:
            raise ValueError("DeepGEMM MegaMoE requires complete finalization")
        if not isinstance(x, torch.Tensor):
            raise TypeError("DeepGEMM MegaMoE requires dense input activations")
        state = w._moe_backend_state
        if not isinstance(state, _DeepGemmMegaMoEState):
            raise TypeError("invalid DeepGEMM MegaMoE state")
        if x.device != state.device:
            raise ValueError("MegaMoE inputs and processed weights must share a device")
        if x.ndim != 2 or x.shape[1] != w.hidden_size:
            raise ValueError(
                f"DeepGEMM MegaMoE input must have shape [tokens, {w.hidden_size}]"
            )
        expected_routing_shape = (x.shape[0], w.top_k)
        if topk_weights is None or tuple(topk_weights.shape) != expected_routing_shape:
            raise ValueError(f"topk_weights must have shape {expected_routing_shape}")
        if topk_ids is None or tuple(topk_ids.shape) != expected_routing_shape:
            raise ValueError(f"topk_ids must have shape {expected_routing_shape}")
        max_num_tokens = plan["persistent_max_num_tokens_per_gpu"]
        if x.shape[0] > max_num_tokens:
            raise ValueError(
                f"DeepGEMM MegaMoE got {x.shape[0]} tokens, but its symmetric "
                f"buffer was sized for {max_num_tokens}"
            )
        if get_pdl() != enable_pdl:
            set_pdl(enable_pdl)
        symm_buffer = _get_symm_buffer(
            state=state,
            process_group=plan.get("process_group"),
            num_experts=w.num_experts,
            top_k=w.top_k,
            hidden_size=w.hidden_size,
            intermediate_size=w.intermediate_size,
            max_num_tokens=max_num_tokens,
        )
        # Physical-ID callers share the warmed int32 input. EPLB staging reads
        # logical IDs directly and widens the mapped slots on store. Staged
        # routing is the buffer's INT64 IDs and is not read again.
        if routing_prepared is None and not routing_staged:
            topk_ids = topk_ids.to(torch.int32)
        output = torch.empty_like(x, dtype=torch.bfloat16)
        _run_mega_moe(
            state,
            symm_buffer,
            x,
            topk_weights,
            topk_ids,
            output,
            None if w.swiglu_arg is None else w.swiglu_arg.limit,
            plan["fast_math"],
            routing_prepared,
            x_quantized=x_quantized,
            routing_staged=routing_staged,
        )
        return output

    def _prepare_deep_gemm_mega_moe_staging_buffers(
        plan: dict[str, Any], w: torch.nn.Module, num_tokens: int
    ) -> MegaMoEStagingBuffers | None:
        """The symmetric-buffer views of a ``num_tokens`` launch, or None.

        None when no shared expert runs in the launch (direct staging writes
        its scales too) or the batch does not fit the buffer.
        """
        state = w._moe_backend_state
        if not isinstance(state, _DeepGemmMegaMoEState):
            raise TypeError("invalid DeepGEMM MegaMoE state")
        max_num_tokens = plan["persistent_max_num_tokens_per_gpu"]
        if not state.num_shared_experts or not 0 < num_tokens <= max_num_tokens:
            return None
        symm_buffer = _get_symm_buffer(
            state=state,
            process_group=plan.get("process_group"),
            num_experts=w.num_experts,
            top_k=w.top_k,
            hidden_size=w.hidden_size,
            intermediate_size=w.intermediate_size,
            max_num_tokens=max_num_tokens,
        )
        return MegaMoEStagingBuffers(
            x=symm_buffer.x[:num_tokens],
            x_sf=symm_buffer.x_sf[:num_tokens],
            shared_x_sf=symm_buffer.shared_l1_acts_sf[:num_tokens],
            shared_block_m=get_block_m_for_mega_moe(
                symm_buffer.group.size(),
                symm_buffer.num_experts,
                symm_buffer.num_max_tokens_per_rank,
                num_tokens,
                symm_buffer.num_topk,
                symm_buffer.mma_type,
            ),
            topk_weights=symm_buffer.topk_weights[:num_tokens],
            topk_idx=symm_buffer.topk_idx[:num_tokens],
        )

    @_register_mega_moe(
        "deep_gemm_mxfp4_mega_moe_apply",
        "mxfp4",
        "tensor_core:f4",
        deep_gemm_mxfp4_mega_moe_process_weights,
    )
    def deep_gemm_mxfp4_mega_moe_apply(*args, **kwargs):
        return _deep_gemm_mega_moe_apply(*args, **kwargs)

    @_register_mega_moe(
        "deep_gemm_mxfp8_mega_moe_apply",
        "fp8",
        "tensor_core:f8",
        deep_gemm_mxfp8_mega_moe_process_weights,
        fp8_scale_block_shape=frozenset({(1, 32)}),
        # Legacy FP8 plans can omit the scale block.
        problem_filter=frozenset({lambda traits: "fp8_scale_block_shape" in traits}),
    )
    def deep_gemm_mxfp8_mega_moe_apply(*args, **kwargs):
        return _deep_gemm_mega_moe_apply(*args, routing_staged=False, **kwargs)

    deep_gemm_mxfp4_mega_moe_apply._tokenspeed_warmup = (  # type: ignore[attr-defined]
        warmup_deep_gemm_mega_moe
    )
    deep_gemm_mxfp8_mega_moe_apply._tokenspeed_warmup = (  # type: ignore[attr-defined]
        warmup_deep_gemm_mega_moe
    )
    deep_gemm_mxfp4_mega_moe_apply._tokenspeed_fuse_shared_expert = (  # type: ignore[attr-defined]
        fuse_deep_gemm_mxfp4_mega_moe_shared_expert
    )
    deep_gemm_mxfp4_mega_moe_apply._tokenspeed_prepare_mega_moe_staging_buffers = (  # type: ignore[attr-defined]
        _prepare_deep_gemm_mega_moe_staging_buffers
    )


if _HAS_MEGA_GATE:

    @register_kernel(
        "moe",
        "router_topk",
        name="deep_gemm_bf16_mega_gate",
        solution="deep_gemm",
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 9),
        ),
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    gate_weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        traits={
            # Warmup compiles every configuration across this token span; small
            # decode batches keep the faster linear + top-k split path.
            "tokens_min": frozenset({MEGA_GATE_MIN_TOKENS}),
            "tokens_max": frozenset({MEGA_GATE_MAX_TOKENS}),
            "experts": frozenset(range(4, 513, 4)),
            "hidden_alignment": frozenset({256}),
            "top_k": frozenset(range(1, 33)),
            "renormalize": frozenset({True}),
            "routing_kind": frozenset({"plain", "bias"}),
            "score_function": frozenset({"sqrt_softplus"}),
            "supports_out": frozenset({False, True}),
            "supports_image_bias": frozenset({False, True}),
        },
        features=frozenset({"expert_dispatch", "token_mask"}),
        priority=Priority.SPECIALIZED,
    )
    def deep_gemm_bf16_mega_gate(
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        top_k: int,
        renormalize: bool,
        correction_bias: torch.Tensor | None,
        hash_indices_table: torch.Tensor | None,
        input_ids: torch.Tensor | None,
        routed_scaling_factor: float,
        *,
        image_bias: torch.Tensor | None = None,
        image_token_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        expert_dispatch: tuple[ExpertDispatch, int] | None = None,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """BF16 router GEMM and sqrt-softplus top-k in one DeepGEMM launch.

        Args:
            hidden_states: Contiguous BF16 router inputs shaped
                ``[tokens, hidden]`` with ``hidden % 256 == 0``.
            gate_weight: Contiguous BF16 router weights shaped
                ``[experts, hidden]`` with ``experts`` in ``4..512`` and
                divisible by 4.
            top_k: Number of experts selected per token (1..32).
            renormalize: Must be True; selected weights are normalized before
                scaling.
            correction_bias: Optional ``[experts]`` selection-only bias.
            hash_indices_table: Must be ``None``; hash routing is unsupported.
            input_ids: Must be ``None``; hash routing is unsupported.
            routed_scaling_factor: Finite scale applied to normalized weights.
            image_bias: Optional ``[experts]`` selection bias replacing
                ``correction_bias`` on masked rows; must be supplied together
                with ``image_token_mask``.
            image_token_mask: Optional ``[tokens]`` bool mask selecting
                ``image_bias`` rows; must be supplied together with
                ``image_bias``.
            token_mask: Optional contiguous ``[tokens]`` bool live-row mask;
                False rows receive expert ID ``-1`` and weight ``0.0``.
            expert_dispatch: Optional ``(ExpertDispatch, ep_rank)`` pair for
                in-kernel logical-to-physical replica mapping.
            out: Optional contiguous ``(topk_weights, topk_ids)`` pair shaped
                ``[tokens, top_k]`` (FP32 and INT64), written in place.

        Returns:
            Tuple ``(topk_weights, topk_ids)`` with FP32 weights and INT64
            expert IDs (physical when ``expert_dispatch`` is given, logical
            otherwise). When ``out`` is given, writes into it in place and
            returns it (see ``bf16_mega_gate``).
        """
        if hash_indices_table is not None or input_ids is not None:
            raise ValueError("deep_gemm_bf16_mega_gate does not route by hash")
        dispatch_kwargs: dict[str, Any] = {}
        if expert_dispatch is not None:
            dispatch, ep_rank = expert_dispatch
            dispatch_kwargs = {
                "ep_rank": ep_rank,
                "to_physical_map": dispatch.replicas,
                "logical_count": dispatch.num_replicas,
            }
        return bf16_mega_gate(
            hidden_states,
            gate_weight,
            top_k,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            correction_bias=correction_bias,
            image_bias=image_bias,
            image_token_mask=image_token_mask,
            token_mask=token_mask,
            out=out,
            **dispatch_kwargs,
        )
