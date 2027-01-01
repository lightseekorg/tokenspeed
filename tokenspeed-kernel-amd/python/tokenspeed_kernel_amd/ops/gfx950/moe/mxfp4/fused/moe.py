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

"""Model-facing fused-MoE entry points and the dispatch policy that picks
warp decode, medium decode, direct/precomputed MFMA decode, package
prefill, or the generic pipelined path by batch size and weight layout.

Distinct from mxfp4/moe.py, which is the staged decode entry taking
precomputed top-k."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._scratch import device_constant
from tokenspeed_kernel_amd._triton import triton
from tokenspeed_kernel_amd.ops.gfx950.moe._common import (
    FnSpecs,
    FusedActivation,
    RaggedTensorMetadata,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._common import (
    _extract_gluon_raw_s,
    _extract_gluon_raw_w,
    _extract_gluon_raw_w_unshuffled,
    _make_dummy,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._layouts import (
    _moe_partial_reduce_shared,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.gemm_api import (
    gluon_mxfp_ragged_matmul,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
    _dynamic_fp8_quantize,
    _quantize_mxfp4_activation,
    fp8_quantize,
    quantize_mxfp4_sorted_scale,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.routing import (
    _ROUTING_METHOD_RENORMALIZE,
    SMALLM_MAX_M,
    _biased_grouped_topk_reference,
    _grouped_topk_reference,
    _has_incomplete_grouped_routing,
    _normalize_route_weights,
    _route_from_topk,
    _softmax_topk_reference,
    _stable_topk_smaller_index,
    _uses_grouped_routing,
    default_biased_grouped_route,
    default_biased_route,
    default_grouped_route,
    default_packed_topk_route,
    default_route,
    default_scaled_route,
    gluon_biased_grouped_fused_route,
    gluon_biased_grouped_route_supported,
    gluon_fused_route,
    gluon_precomputed_topk_flat_m1_route,
    gluon_precomputed_topk_fused_route,
    gluon_precomputed_topk_route_supported,
    gluon_route_supported,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.tuning import (
    _CONCENTRATED_WIDE_ROWS,
    _LOCAL_ROUTE_MAP_ROWS,
    _ROUTE_TILE_MAX_M,
    _RouteTileConfig,
    _select_direct_stage1_prefetch_tiles,
    _select_direct_stage2_deferred_block_n,
    _select_grouped_moe_config,
    _select_route_tile_config,
    _select_route_tile_stage2_single_round_jobs,
    _select_sorted_moe_config,
    _stage1_wide_tile,
    _stage2_wide_tile,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.warp_decode import (
    W_LAYOUT_GDOT128,
    W_LAYOUT_N16,
    _gluon_mxfp4_fp8_warp_decode_moe,
    _warp_decode_precomputed_situ_dedup_stage1_kernel,
    _warp_decode_precomputed_situ_sorted_stage1_kernel,
    _warp_decode_precomputed_situ_stage1_kernel,
    _warp_decode_sorted_fused_kernel,
    _warp_decode_sorted_stage1_splitk_kernel,
    _warp_decode_sorted_stage2_fp8_mxfp4_kernel,
    _warp_decode_stage2_fp8_mxfp4_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
    single_chunk_histogram_tile,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import n16_mxfp4_shape
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage1 import (
    B_LAYOUT_GDOT128,
    B_LAYOUT_N16,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (
    gluon_mxfp4_moe_stage2_reduce_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale import (
    can_gather_scale_words,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
    MXFP4_BLOCK,
    empty_swizzled_cdna4_mxfp4_scale,
    is_swizzled_cdna4_mxfp4_scale,
)

_DEFAULT_SWIGLU_ALPHA = 1.702


_DEFAULT_SWIGLU_LIMIT = 7.0


_DEFAULT_SWIGLU_BETA = 1.0


_DEFAULT_SWIGLU_ACT = FusedActivation(
    FnSpecs("swiglu"),
    (_DEFAULT_SWIGLU_ALPHA, _DEFAULT_SWIGLU_LIMIT, _DEFAULT_SWIGLU_BETA),
)


# Module state because the launch has to cross the runtime's MoE layer and the
# kernel interface, which take no per-call callbacks. Each
# between_package_prefill_stages block adds and removes only its own launch.
_BETWEEN_PACKAGE_PREFILL_STAGES: list[Callable[[], None]] = []


@contextmanager
def between_package_prefill_stages(launch: Callable[[], None]) -> Iterator[None]:
    """Launch ``launch`` once, between the next package prefill's GEMMs.

    The calling stream runs it after the gate/up GEMM and before the down
    GEMM of the first package prefill inside the block, or on leaving the
    block if none ran there.
    """
    _BETWEEN_PACKAGE_PREFILL_STAGES.append(launch)
    try:
        yield
    except BaseException:
        if launch in _BETWEEN_PACKAGE_PREFILL_STAGES:
            _BETWEEN_PACKAGE_PREFILL_STAGES.remove(launch)
        raise
    if launch in _BETWEEN_PACKAGE_PREFILL_STAGES:
        _BETWEEN_PACKAGE_PREFILL_STAGES.remove(launch)
        launch()


def _swiglu_activation(alpha: float, limit: float, beta: float) -> FusedActivation:
    if (
        float(alpha) == _DEFAULT_SWIGLU_ALPHA
        and float(limit) == _DEFAULT_SWIGLU_LIMIT
        and float(beta) == _DEFAULT_SWIGLU_BETA
    ):
        return _DEFAULT_SWIGLU_ACT
    return FusedActivation(
        FnSpecs("swiglu"),
        (float(alpha), float(limit), float(beta)),
    )


def _mxfp4_input_metadata(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> tuple[int, int, torch.device, torch.dtype]:
    if isinstance(hidden_states, tuple):
        packed, _ = hidden_states
        if packed.ndim != 2 or packed.dtype != torch.uint8:
            raise ValueError("packed MXFP4 input must be rank-2 uint8")
        return packed.shape[0], packed.shape[1] * 2, packed.device, torch.bfloat16
    return (*hidden_states.shape, hidden_states.device, hidden_states.dtype)


def _validate_deferred_out(
    output: torch.Tensor,
    *,
    tokens: int,
    topk: int,
    width: int,
    device: torch.device,
    inputs: tuple[torch.Tensor | None, ...],
) -> None:
    """Check a caller-owned ``[tokens * topk, width]`` BF16 route destination."""
    if (
        output.shape != (tokens * topk, width)
        or output.dtype != torch.bfloat16
        or output.device != device
        or not output.is_contiguous()
    ):
        raise ValueError("deferred output must be contiguous colocated BF16 routes")
    if not output.numel():
        return
    start = output.data_ptr()
    end = start + output.numel() * output.element_size()
    for tensor in inputs:
        if tensor is None or not tensor.numel():
            continue
        # Cheap common case: the whole input allocation is disjoint. Eager
        # small-M prefill is host bound, so avoid the span walk below.
        storage = tensor.untyped_storage()
        base = storage.data_ptr()
        if base + storage.nbytes() <= start or end <= base:
            continue
        if tensor.device != device:
            continue
        # Disjoint views of one symmetric heap are valid. Include the full
        # addressed span of strided inputs, including gaps between rows.
        offsets = [
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        ]
        first = (
            tensor.data_ptr()
            + sum(min(0, offset) for offset in offsets) * tensor.element_size()
        )
        last = (
            tensor.data_ptr()
            + (1 + sum(max(0, offset) for offset in offsets)) * tensor.element_size()
        )
        if first < end and start < last:
            raise ValueError("deferred output must not overlap an input")


def _resolve_mxfp4_activation(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return token-ordered E2M1 data and CDNA4 E8M0 scales."""
    if isinstance(hidden_states, tuple):
        if x_quantized is not None:
            raise ValueError("MXFP4 input cannot supply two quantized pairs")
        x_quantized = hidden_states
    elif x_quantized is None:
        return _quantize_mxfp4_activation(hidden_states)

    rows, width, device, _ = _mxfp4_input_metadata(hidden_states)
    packed, scales = x_quantized
    if packed.shape != (rows, width // 2):
        raise ValueError("packed MXFP4 input does not match hidden states")
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError("MXFP4 input and scales must use uint8 storage")
    if (
        not packed.is_contiguous()
        or packed.device != device
        or scales.device != device
        or scales.ndim != 2
        or not is_swizzled_cdna4_mxfp4_scale(scales)
        or scales.shape[0] < triton.cdiv(width // MXFP4_BLOCK, 8) * 8 * 32
        or scales.shape[1] < triton.cdiv(rows, 32)
    ):
        raise ValueError(
            "MXFP4 input must use contiguous data and complete CDNA4-swizzled "
            "scales on the hidden-state device"
        )
    return packed, scales


# Tuned decode dispatch defaults (rocprofv3 real-GPU tuned). Decode owns the
# small-M regime below the package-prefill gate; the kernel is chosen purely by
# batch size and whether the caller supplied precomputed top-k:
#   M <= _DIRECT_DECODE_MAX_M                       -> direct top-k MXFP4 MFMA decode
#   _PRECOMPUTED_MFMA_MIN_M <= M <= _DECODE_MAX_M   -> precomputed-activation MFMA decode
#   (no precomputed top-k) M <= _DECODE_MAX_M       -> route-owned direct decode
# These replace the former GLUON_MXFP4_* environment overrides.
_DECODE_MAX_M = 8


_DIRECT_DECODE_MAX_M = 2


_DEFERRED_DIRECT_DECODE_MAX_M = 16


_PRECOMPUTED_MFMA_MIN_M = 4


# Widest activation the precomputed-SiTU entry point serves with the
# warp-decode kernels; anything wider goes to package prefill.
#
# Package prefill tiles routed rows into BLOCK_M=128 groups, which pays off once
# a batch fills those tiles. Speculative decode never does: with EAGLE3 the
# decode width is concurrency x num_draft_tokens, so a Kimi-K3 batch of 8 is 32
# rows spread over hundreds of experts and the tiles are almost entirely
# padding, so speculative-verify widths take the warp decode. 288 keeps 48
# requests' 6-token verify here, where the sorted tiles still beat package
# prefill.
_SITU_WARP_DECODE_MAX_M = 288


_ROUTE_OWNED_MIN_M = 1


_DIRECT_STAGE2_BLOCK_N = 16
_DIRECT_STAGE2_BLOCK_K = 128


# Key: hidden width, intermediate width, global experts, top-k. Finalized
# decode up to this many rows takes the direct path with the slot-parallel
# stage 2, whose short K keeps the per-token top-k chain latency bound. The
# direct path reloads an expert's weights for every route to it, so the
# sorted path wins from two DeepSeek V4.1 verify blocks (12 rows) on.
_SLOT_PARALLEL_DIRECT_DECODE_MAX_M = {(5120, 576, 384, 6): 6}


def _select_direct_stage2_tiles(
    num_tokens: int,
    *,
    ep_deferred: bool,
    hidden_dim: int,
    inter_dim: int,
    num_local_experts: int,
    num_experts: int | None,
    top_k: int,
) -> tuple[int, int]:
    """Return the rocprof-tuned gfx950 ``(BLOCK_N, BLOCK_K)`` pair."""
    if not ep_deferred:
        return _DIRECT_STAGE2_BLOCK_N, _DIRECT_STAGE2_BLOCK_K
    # Wide output tiles amortize deferred expert stores at the largest captured
    # batch; deeper K tiles shorten the four-tile dependency chain at M <= 8.
    block_n = _select_direct_stage2_deferred_block_n(
        num_tokens,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_local_experts=num_local_experts,
        num_experts=num_experts,
        top_k=top_k,
    )
    if block_n is None:
        block_n = 32 if num_tokens >= 16 else _DIRECT_STAGE2_BLOCK_N
    block_k = 256 if num_tokens <= 8 else _DIRECT_STAGE2_BLOCK_K
    return block_n, block_k


_A8W4_STAGE1_NUM_BUFFERS = 2
_A8W4_STAGE2_NUM_WARPS = 1
# 2..16-row route-direct batches run repeated experts once (verify routes overlap ~28%).
_A8W4_STAGE1_DEDUP_MIN_M = 2
_A8W4_STAGE1_DEDUP_MAX_M = 16
# From two rows, sorted expert tiles beat the per-route decode.
_A8W4_SORTED_STAGE1_MIN_M = 2
# The decode rows that sort their routes by expert, padding each expert to a
# multiple of this block; a sort made upstream in that layout replaces their own.
A8W4_SORTED_DECODE_ROWS = range(_A8W4_SORTED_STAGE1_MIN_M, _SITU_WARP_DECODE_MAX_M + 1)
A8W4_SORT_BLOCK_SIZE = 16
# From this many rows, N16 W13 splits K across a CTA's warps
# (register-streamed, no LDS ring).
_A8W4_SORTED_STAGE1_SPLITK_MIN_M = 24
_A8W4_SORTED_STAGE1_SPLIT_K = 4
_A8W4_SORTED_STAGE1_SPLITK_BLOCK_N = 64
# Deal the valid 16-row blocks' tiles to this many XCDs in contiguous runs, so
# a block's tiles and an expert's blocks share one L2.
_A8W4_SORTED_VALID_XCDS = 8
# These rows run W13 and W2 of the N16 sorted decode in one launch, ordered by
# ready counters; larger batches fill the GPU with either stage alone.
_A8W4_SORTED_FUSED_ROWS = range(16, 49)
_SORTED_READY_STRIDE = 32  # int32 words: each block's counters own a 128-byte line
_SORTED_READY: dict[torch.device, torch.Tensor] = {}
_SORTED_READY_REGION: Callable[[], AbstractContextManager[object]] = nullcontext
_A8W4_SORTED_STAGE2_N_TILES = 4
# Through this many tokens, 64-column warp tiles spread W2 over more programs.
_A8W4_SORTED_STAGE2_NARROW_MAX_M = 48


def _select_a8w4_stage2_block_n(num_tokens: int) -> int:
    """Keep the combined-top-k stage-2 grid near a fixed machine-wave count."""
    if num_tokens <= 8:
        return 16
    if num_tokens <= 16:
        return 32
    if num_tokens <= 32:
        return 64
    return 128


def _use_a8w4_combined_topk(num_tokens: int, fuse_shared_down: bool) -> bool:
    """Select widths where in-CTA top-k reduction beats split reduction."""
    return not fuse_shared_down and 8 <= num_tokens <= 16


def _situ_intermediate_scale(device: torch.device, max_abs: float) -> torch.Tensor:
    """The FP8 scale ``[1]`` that maps ``max_abs`` to E4M3's largest value."""
    return device_constant(
        ("situ_intermediate_scale", max_abs),
        device,
        lambda: torch.full((1,), max_abs / 448.0, dtype=torch.float32, device=device),
    )


def _situ_package_prefill(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight,
    w2_weight,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    situ_beta: float,
    situ_linear_beta: float,
    out_dtype: torch.dtype,
    out: torch.Tensor | None,
    expert_start: int,
    global_num_experts: int | None,
    activation_format: str,
) -> torch.Tensor | None:
    """Run SiTU prefill through the block-ragged package with precomputed routes."""
    rows = _mxfp4_input_metadata(hidden_states)[0]
    data = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
    return _maybe_gluon_package_mxfp4_prefill(
        hidden_states,
        data.new_empty((rows, 0), dtype=torch.bfloat16),
        w13_weight,
        w2_weight,
        prefer_wide=False,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        top_k=int(topk_ids.shape[1]),
        correction_bias=None,
        n_group=0,
        topk_group=0,
        routed_scaling_factor=1.0,
        normalize_topk_weights=True,
        routing_method_type=0,
        precomputed_topk_weights=topk_weights,
        precomputed_topk_ids=topk_ids,
        out_dtype=out_dtype,
        swiglu_alpha=float(situ_beta),
        swiglu_limit=0.0,
        swiglu_beta=0.0,
        do_finalize=True,
        x_quantized=None,
        situ_linear_beta=float(situ_linear_beta),
        expert_start=expert_start,
        global_num_experts=global_num_experts,
        out=out,
        activation_format=activation_format,
    )


def _n16_situ_bank(w13_weight, w2_weight, w13_mx_scale, w2_mx_scale):
    """(experts, hidden, intermediate) of an N16 expert bank, else None.

    A rank-6 W13 tensor is an N16 bank (``n16_weights.py``); inconsistent N16
    cells raise instead of falling through to another layout.
    """
    if not isinstance(w13_weight, torch.Tensor) or w13_weight.ndim != 6:
        return None
    return n16_mxfp4_shape(w13_weight, w13_mx_scale, w2_weight, w2_mx_scale)


def set_sorted_ready_region(
    region: Callable[[], AbstractContextManager[object]],
) -> None:
    """Allocate the one-launch sorted decode's ready counters inside ``region()``.

    The counters are process-wide and keep their values across calls, so a
    runtime that releases memory passes a scope that preserves their storage,
    before the first decode.

    Args:
        region: Zero-argument factory returning the context manager entered
            when the persistent ready-counter storage is first allocated.
    """
    global _SORTED_READY_REGION
    _SORTED_READY_REGION = region


def _sorted_ready_counters(device: torch.device, blocks: int) -> torch.Tensor | None:
    """The ready counters of the one-launch sorted decode, else None.

    Every launch leaves each counter at a multiple of the kernel's period, so
    the device's launches share one buffer;
    they must not run concurrently (the routed experts stay on the forward
    stream). The buffer is allocated outside graph capture, at the first eager
    call, for the largest decode batch, inside the region
    :func:`set_sorted_ready_region` registered.
    """
    ready = _SORTED_READY.get(device)
    if ready is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
            _max_padded_route_capacity,
        )

        max_blocks = (
            _max_padded_route_capacity(
                _SITU_WARP_DECODE_MAX_M * 16, 896, A8W4_SORT_BLOCK_SIZE
            )
            // A8W4_SORT_BLOCK_SIZE
        )
        with _SORTED_READY_REGION():
            ready = torch.zeros(
                max(max_blocks, blocks) * _SORTED_READY_STRIDE,
                dtype=torch.int32,
                device=device,
            )
        _SORTED_READY[device] = ready
    if ready.numel() < blocks * _SORTED_READY_STRIDE:
        return None
    return ready


def gluon_mxfp4_fp8_precomputed_situ(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight,
    w2_weight,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    situ_beta: float,
    situ_linear_beta: float,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    shared_input: torch.Tensor | None = None,
    shared_weight: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
    expert_start: int = 0,
    global_num_experts: int | None = None,
    prefill_activation_format: str = "e2m1",
    defer_topk_reduce: bool = False,
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    sorted_routes: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Run SiTU decode (route-direct, combined top-k, or expert-sorted tiles)
    or block-ragged SiTU prefill.

    ``expert_start`` and ``global_num_experts`` describe a contiguous local EP
    shard. Global top-k IDs outside that shard contribute zero to this rank.

    ``defer_topk_reduce`` returns the route-direct and expert-sorted decodes'
    per-slot rows, ``[M * top_k, N]`` token-major,
    instead of launching their top-k reduce, for a consumer that sums them in
    slot order; other paths ignore it.

    A ``(packed, scales)`` pair of E2M1 rows and CDNA4-swizzled scales is
    accepted for the E2M1 prefill package, which then skips its quantize.

    ``x_quantized`` is ``hidden_states``'s FP8 E4M3 copy and per-tensor scale
    as ``_dynamic_fp8_quantize`` returns them, produced upstream; decode then
    skips its own quantize.

    ``sorted_routes`` is ``(sorted_ids, sorted_weights, sorted_expert_ids,
    num_valid_ids)`` of these routes over the local experts in
    ``gluon_moe_sorting``'s block-16 format, produced upstream; the
    expert-sorted decode then skips its sort. Other paths ignore it.
    """
    n16_shape = _n16_situ_bank(w13_weight, w2_weight, w13_mx_scale, w2_mx_scale)
    if isinstance(hidden_states, tuple):
        rows = _mxfp4_input_metadata(hidden_states)[0]
        if (
            rows <= _SITU_WARP_DECODE_MAX_M
            or prefill_activation_format != "e2m1"
            or shared_input is not None
            or shared_weight is not None
            or out_dtype != torch.bfloat16
            or topk_ids.shape != (rows, topk_ids.shape[1])
            or topk_weights.shape != topk_ids.shape
            or situ_beta <= 0.0
            or situ_linear_beta <= 0.0
        ):
            return None
        return _situ_package_prefill(
            hidden_states,
            topk_weights,
            topk_ids,
            w13_weight,
            w2_weight,
            w13_mx_scale=w13_mx_scale,
            w2_mx_scale=w2_mx_scale,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            out_dtype=out_dtype,
            out=out,
            expert_start=expert_start,
            global_num_experts=global_num_experts,
            activation_format="e2m1",
        )
    if (
        hidden_states.ndim != 2
        or hidden_states.shape[0] <= 0
        or hidden_states.dtype != torch.bfloat16
        or out_dtype != torch.bfloat16
        or topk_ids.ndim != 2
        or topk_weights.shape != topk_ids.shape
        or situ_beta <= 0.0
        or situ_linear_beta <= 0.0
    ):
        return None

    M, D = hidden_states.shape
    TOPK = int(topk_ids.shape[1])
    fuse_shared_down = shared_input is not None or shared_weight is not None
    if fuse_shared_down:
        if shared_input is None or shared_weight is None:
            raise ValueError("shared input and weight must be provided together")
        if (
            tuple(shared_input.shape) != (M, 768)
            or tuple(shared_weight.shape) != (7168, 768)
            or shared_input.dtype != torch.bfloat16
            or shared_weight.dtype != torch.bfloat16
            or not shared_input.is_cuda
            or not shared_weight.is_cuda
            or not shared_input.is_contiguous()
            or not shared_weight.is_contiguous()
            or shared_input.device != hidden_states.device
            or shared_weight.device != hidden_states.device
        ):
            raise ValueError(
                "shared down fusion requires contiguous colocated BF16 "
                "[M, 768] input and [7168, 768] weight"
            )
    if expert_start < 0:
        raise ValueError("expert_start must be non-negative")
    if M > _SITU_WARP_DECODE_MAX_M:
        if fuse_shared_down:
            return None
        return _situ_package_prefill(
            hidden_states,
            topk_weights,
            topk_ids,
            w13_weight,
            w2_weight,
            w13_mx_scale=w13_mx_scale,
            w2_mx_scale=w2_mx_scale,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            out_dtype=out_dtype,
            out=out,
            expert_start=expert_start,
            global_num_experts=global_num_experts,
            activation_format=prefill_activation_format,
        )

    if n16_shape is not None:
        num_local_experts = n16_shape[0]
    else:
        w13_raw = _extract_gluon_raw_w(w13_weight)
        w2_raw = _extract_gluon_raw_w(w2_weight)
        w13_scale = _extract_gluon_raw_s(w13_mx_scale)
        w2_scale = _extract_gluon_raw_s(w2_mx_scale)
        if not all(
            isinstance(t, torch.Tensor) for t in (w13_raw, w2_raw, w13_scale, w2_scale)
        ):
            return None
        if not (
            w13_raw.ndim == 3
            and w2_raw.ndim == 3
            and w13_raw.dtype == torch.uint8
            and w2_raw.dtype == torch.uint8
            and bool(getattr(w13_raw, "is_shuffled_for_gluon_dot", False))
            and bool(getattr(w2_raw, "is_shuffled_for_gluon_dot", False))
        ):
            return None
        num_local_experts = int(w13_raw.shape[0])

    if global_num_experts is None:
        global_num_experts = num_local_experts
    if (
        global_num_experts < num_local_experts
        or expert_start + num_local_experts > global_num_experts
    ):
        raise ValueError("local expert range exceeds global expert count")

    if n16_shape is not None:
        _, weight_d, i_dim = n16_shape
        if weight_d != D:
            return None
        w_layout = W_LAYOUT_N16.value
        two_i, N = 2 * i_dim, weight_d
        w13_raw, w2_raw = w13_weight, w2_weight
        # N16 scale panels hold the same bytes per 32 rows as the CDNA4
        # tensors; viewed as (E, K_scale_padded * 32, N / 32) with
        # stride(-2) == 1 they take the kernels' existing scale addressing.
        w13_scale = w13_mx_scale.view(num_local_experts, two_i // 32, -1).transpose(
            1, 2
        )
        w2_scale = w2_mx_scale.view(num_local_experts, N // 32, -1).transpose(1, 2)
        # N16 stage 2 narrows its expert-scaled weight and scale byte offsets
        # to int32 for faster buffer loads. Reject a bank that could wrap them.
        if w2_raw.numel() >= 1 << 31 or w2_scale.numel() * 4 >= 1 << 31:
            raise ValueError("N16 W2 weight and scale offsets must fit int32")
        # The N16 decode paths read only the expert stride of each bank.
        w13_strides = (w13_raw.stride(0), two_i, 1)
        w2_strides = (w2_raw.stride(0), N, 1)
        n_phys_w2 = N
    else:
        w_layout = W_LAYOUT_GDOT128.value
        two_i = int(w13_raw.shape[2])
        if two_i % 2 or int(getattr(w13_raw, "original_k_pk", 0)) * 2 != D:
            return None
        i_dim = two_i // 2
        N = int(getattr(w2_raw, "original_n", int(w2_raw.shape[2])))
        if int(getattr(w2_raw, "original_k_pk", 0)) * 2 != i_dim or N != D:
            return None
        w13_strides = (w13_raw.stride(0), w13_raw.stride(-2), w13_raw.stride(-1))
        w2_strides = (w2_raw.stride(0), w2_raw.stride(-2), w2_raw.stride(-1))
        n_phys_w2 = int(w2_raw.shape[2])

    # Tiny-M kernels index routing tensors as flat [M * TOPK] arrays. Preserve
    # that contract when the caller supplies an otherwise valid strided view.
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    if x_quantized is None:
        x_fp8, x_scale = _dynamic_fp8_quantize(hidden_states)
    else:
        x_fp8, x_scale = x_quantized
        if (
            x_fp8.shape != hidden_states.shape
            or x_fp8.dtype != torch.float8_e4m3fn
            or not x_fp8.is_contiguous()
            or x_scale.shape != (1,)
            or x_scale.dtype != torch.float32
        ):
            raise ValueError("x_quantized must be the input's FP8 copy and scale")
    inter_scale = _situ_intermediate_scale(
        hidden_states.device, float(situ_beta * situ_linear_beta)
    )
    use_sorted_route_tiles = (
        M >= _A8W4_SORTED_STAGE1_MIN_M
        and i_dim == 384
        # Sorted W2 tiles load whole BLOCK_N column tiles without a column mask.
        and N % (128 * _A8W4_SORTED_STAGE2_N_TILES) == 0
        and not fuse_shared_down
        and expert_start == 0
        and global_num_experts == num_local_experts
    )
    if not use_sorted_route_tiles:
        inter = torch.empty(
            (M * TOPK, i_dim),
            dtype=torch.float8_e4m3fn,
            device=hidden_states.device,
        )
    if out is None:
        out = torch.empty((M, N), dtype=out_dtype, device=hidden_states.device)
    elif (
        tuple(out.shape) != (M, N)
        or out.dtype != out_dtype
        or out.device != hidden_states.device
        or out.stride(1) != 1
        or out.stride(0) < N
    ):
        raise ValueError("SiTU output must be a row-major colocated [M, N] tensor")
    if fuse_shared_down:
        if shared_out is None:
            shared_out = torch.empty(
                (M, 7168), dtype=torch.bfloat16, device=hidden_states.device
            )
        elif (
            tuple(shared_out.shape) != (M, 7168)
            or shared_out.dtype != torch.bfloat16
            or shared_out.device != hidden_states.device
            or not shared_out.is_contiguous()
        ):
            raise ValueError(
                "shared output must be contiguous colocated BF16 [M, 7168]"
            )
    elif shared_out is not None:
        raise ValueError("shared output requires shared input and weight")
    dummy_bias = _make_dummy(hidden_states.device, torch.float32, 1)

    block_n = 128
    block_k = 256
    num_warps = 4
    k_iters = (D + block_k - 1) // block_k
    even_k = D % block_k == 0
    num_buffers = min(_A8W4_STAGE1_NUM_BUFFERS, k_iters + (1 if even_k else 0))
    if use_sorted_route_tiles and sorted_routes is not None:
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
            _max_padded_route_capacity,
        )

        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids = sorted_routes
        capacity = _max_padded_route_capacity(
            M * TOPK, num_local_experts, A8W4_SORT_BLOCK_SIZE
        )
        if (
            sorted_ids.shape != (capacity,)
            or sorted_weights.shape != (capacity,)
            or sorted_expert_ids.shape != (triton.cdiv(capacity, A8W4_SORT_BLOCK_SIZE),)
            or num_valid_ids.shape != (2,)
            or sorted_ids.dtype != torch.int32
            or sorted_weights.dtype != torch.float32
            or sorted_expert_ids.dtype != torch.int32
            or num_valid_ids.dtype != torch.int32
        ):
            raise ValueError("sorted routes must match gluon_moe_sorting's buffers")
    elif use_sorted_route_tiles:
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
            gluon_moe_sorting,
        )

        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            _,
        ) = gluon_moe_sorting(
            topk_ids,
            topk_weights,
            num_local_experts,
            N,
            out_dtype,
            A8W4_SORT_BLOCK_SIZE,
            use_minimum_route_chunks=True,
            expert_start=expert_start,
            out=out,
            runtime_rows=False,
            deterministic_order=False,
            single_chunk=False,
        )
    if use_sorted_route_tiles:
        inter = torch.empty(
            (int(sorted_ids.shape[0]), i_dim),
            dtype=torch.float8_e4m3fn,
            device=hidden_states.device,
        )
    sorted_ready = None
    if (
        use_sorted_route_tiles
        and M in _A8W4_SORTED_FUSED_ROWS
        and w_layout == W_LAYOUT_N16.value
    ):
        sorted_ready = _sorted_ready_counters(
            hidden_states.device, int(sorted_expert_ids.shape[0])
        )
    split_k = _A8W4_SORTED_STAGE1_SPLIT_K
    # One step ahead in the fused launch: fewer registers keep more programs
    # of both stages resident.
    prefetch = 1 if sorted_ready is not None else 2
    use_splitk = (
        use_sorted_route_tiles
        and (sorted_ready is not None or M >= _A8W4_SORTED_STAGE1_SPLITK_MIN_M)
        and w_layout == W_LAYOUT_N16.value
        and D % (128 * split_k) == 0
        and D // (128 * split_k) >= prefetch
        and i_dim % (_A8W4_SORTED_STAGE1_SPLITK_BLOCK_N // 2) == 0
        and x_fp8.stride(1) == 1
        and split_k == num_warps
    )
    if use_splitk and sorted_ready is None:
        _warp_decode_sorted_stage1_splitk_kernel[
            (
                int(sorted_expert_ids.shape[0])
                * (2 * i_dim // _A8W4_SORTED_STAGE1_SPLITK_BLOCK_N),
            )
        ](
            x_fp8.view(torch.uint8),
            w13_raw,
            w13_scale,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            inter,
            M,
            D,
            i_dim,
            x_fp8.stride(0),
            w13_strides[0],
            w13_scale.stride(0),
            inter.stride(0),
            x_scale,
            inter_scale,
            TOPK=TOPK,
            K_ITERS=D // (128 * split_k),
            SPLIT_K=split_k,
            PREFETCH=prefetch,
            BLOCK_N=_A8W4_SORTED_STAGE1_SPLITK_BLOCK_N,
            SITU_BETA=float(situ_beta),
            SITU_LINEAR_BETA=float(situ_linear_beta),
            EXPERT_START=expert_start,
            NUM_LOCAL_EXPERTS=num_local_experts,
            VALID_XCDS=_A8W4_SORTED_VALID_XCDS,
            num_warps=split_k,
        )
    elif use_sorted_route_tiles:
        if sorted_ready is None:
            grid = (int(sorted_expert_ids.shape[0]) * triton.cdiv(two_i, block_n),)
            _warp_decode_precomputed_situ_sorted_stage1_kernel[grid](
                x_fp8.view(torch.uint8),
                w13_raw,
                w13_scale,
                sorted_ids,
                sorted_expert_ids,
                num_valid_ids,
                inter,
                M,
                D,
                i_dim,
                x_fp8.stride(0),
                x_fp8.stride(1),
                w13_strides[0],
                w13_strides[1],
                w13_strides[2],
                w13_scale.stride(0),
                w13_scale.stride(-2),
                w13_scale.stride(-1),
                inter.stride(0),
                inter.stride(1),
                x_scale,
                inter_scale,
                dummy_bias,
                TOPK=TOPK,
                BLOCK_K=block_k,
                BLOCK_N=block_n,
                BLOCK_M=16,
                NUM_BUFFERS=num_buffers,
                NUM_WARPS=num_warps,
                W_LAYOUT=w_layout,
                EVEN_K=even_k,
                HAS_BIAS=False,
                SITU_BETA=float(situ_beta),
                SITU_LINEAR_BETA=float(situ_linear_beta),
                EXPERT_START=expert_start,
                NUM_LOCAL_EXPERTS=num_local_experts,
                VALID_XCDS=_A8W4_SORTED_VALID_XCDS,
                num_warps=num_warps,
            )
    else:
        grid = (M * triton.cdiv(two_i, block_n) * TOPK,)
        stage1_kernel = (
            _warp_decode_precomputed_situ_dedup_stage1_kernel
            if _A8W4_STAGE1_DEDUP_MIN_M <= M <= _A8W4_STAGE1_DEDUP_MAX_M
            and TOPK & (TOPK - 1) == 0
            else _warp_decode_precomputed_situ_stage1_kernel
        )
        stage1_kernel[grid](
            x_fp8.view(torch.uint8),
            w13_raw,
            w13_scale,
            topk_ids,
            inter,
            M,
            D,
            i_dim,
            x_fp8.stride(0),
            x_fp8.stride(1),
            topk_ids.stride(0),
            topk_ids.stride(1),
            w13_strides[0],
            w13_strides[1],
            w13_strides[2],
            w13_scale.stride(0),
            w13_scale.stride(-2),
            w13_scale.stride(-1),
            inter.stride(0),
            inter.stride(1),
            x_scale,
            inter_scale,
            dummy_bias,
            TOPK=TOPK,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            BLOCK_M=16,
            NUM_BUFFERS=num_buffers,
            NUM_WARPS=num_warps,
            W_LAYOUT=w_layout,
            EVEN_K=even_k,
            HAS_BIAS=False,
            SITU_BETA=float(situ_beta),
            SITU_LINEAR_BETA=float(situ_linear_beta),
            EXPERT_START=expert_start,
            NUM_LOCAL_EXPERTS=num_local_experts,
            num_warps=num_warps,
        )

    if use_sorted_route_tiles:
        partial = torch.empty(
            (M * TOPK, N), dtype=out_dtype, device=hidden_states.device
        )
        sorted_stage2_num_warps = _A8W4_SORTED_STAGE2_N_TILES
        sorted_stage2_block_n = sorted_stage2_num_warps * (
            64 if M <= _A8W4_SORTED_STAGE2_NARROW_MAX_M else 128
        )
        sorted_blocks = int(sorted_expert_ids.shape[0])
        sorted_stage2_programs = sorted_blocks * triton.cdiv(N, sorted_stage2_block_n)
        if sorted_ready is not None:
            if use_splitk:
                block_n = _A8W4_SORTED_STAGE1_SPLITK_BLOCK_N
            num_n1 = triton.cdiv(two_i, block_n)
            _warp_decode_sorted_fused_kernel[
                (sorted_blocks * num_n1 + sorted_stage2_programs,)
            ](
                x_fp8.view(torch.uint8),
                w13_raw,
                w13_scale,
                w2_raw,
                w2_scale,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                inter,
                partial,
                sorted_ready,
                M,
                D,
                N,
                i_dim,
                sorted_blocks,
                x_fp8.stride(0),
                x_fp8.stride(1),
                w13_strides[0],
                w13_strides[1],
                w13_strides[2],
                w13_scale.stride(0),
                w13_scale.stride(-2),
                w13_scale.stride(-1),
                inter.stride(0),
                inter.stride(1),
                w2_strides[0],
                w2_strides[1],
                w2_strides[2],
                w2_scale.stride(0),
                w2_scale.stride(-2),
                w2_scale.stride(-1),
                partial.stride(0),
                partial.stride(1),
                x_scale,
                inter_scale,
                dummy_bias,
                TOPK=TOPK,
                BLOCK_K1=block_k,
                BLOCK_N1=block_n,
                NUM_BUFFERS=num_buffers,
                NUM_WARPS=num_warps,
                BLOCK_N2=sorted_stage2_block_n,
                EVEN_K=even_k,
                SITU_BETA=float(situ_beta),
                SITU_LINEAR_BETA=float(situ_linear_beta),
                EXPERT_START=expert_start,
                NUM_LOCAL_EXPERTS=num_local_experts,
                DIRECT_STORE=True,
                READY_STRIDE=_SORTED_READY_STRIDE,
                I_PACKED=i_dim // 2,
                NUM_N1=num_n1,
                STAGE1_SPLITK=use_splitk,
                K_ITERS=D // (128 * split_k),
                PREFETCH=prefetch,
                VALID_XCDS=_A8W4_SORTED_VALID_XCDS,
                num_warps=num_warps,
                **extern_compile_options(),
            )
        else:
            _warp_decode_sorted_stage2_fp8_mxfp4_kernel[(sorted_stage2_programs,)](
                inter,
                w2_raw,
                w2_scale,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                partial,
                M,
                N,
                n_phys_w2,
                i_dim,
                inter.stride(0),
                inter.stride(1),
                w2_strides[0],
                w2_strides[1],
                w2_strides[2],
                w2_scale.stride(0),
                w2_scale.stride(-2),
                w2_scale.stride(-1),
                partial.stride(0),
                partial.stride(1),
                inter_scale,
                I_PACKED=i_dim // 2,
                TOPK=TOPK,
                BLOCK_M=16,
                BLOCK_K=128,
                BLOCK_N=sorted_stage2_block_n,
                NUM_WARPS_N=sorted_stage2_num_warps,
                W_LAYOUT=w_layout,
                EXPERT_START=expert_start,
                NUM_LOCAL_EXPERTS=num_local_experts,
                VALID_XCDS=_A8W4_SORTED_VALID_XCDS,
                num_warps=sorted_stage2_num_warps,
            )
        if defer_topk_reduce:
            # Without EP all routes are local, so every slot row is written.
            return partial
        reduce_block_n = 256
        reduce_programs = M * triton.cdiv(N, reduce_block_n)
        gluon_mxfp4_moe_stage2_reduce_kernel[(reduce_programs,)](
            partial,
            out,
            M,
            N,
            TOPK * partial.stride(0),
            partial.stride(0),
            partial.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=1,
            BLOCK_N=reduce_block_n,
            TOP_K=TOPK,
            # The sort drops routes that name no local expert, leaving their
            # partial rows unwritten.
            MASK_INVALID_ROUTES=True,
            route_ids_ptr=topk_ids,
            stride_rt=topk_ids.stride(0),
            stride_rs=topk_ids.stride(1),
            expert_start=expert_start,
            num_experts=num_local_experts,
            num_warps=1,
        )
        return out

    # Accumulate all routed experts in each output CTA when the reduction does
    # not also own the shared-expert projection. Scaling BLOCK_N with M keeps
    # enough one-wave CTAs resident while avoiding the partial tensor and a
    # separate top-k reduction.
    combine_topk = _use_a8w4_combined_topk(M, fuse_shared_down)
    if combine_topk:
        stage2_out = out
        stage2_stride_om = out.stride(0)
    else:
        stage2_out = torch.empty(
            (M * TOPK, N), dtype=out_dtype, device=hidden_states.device
        )
        stage2_stride_om = stage2_out.stride(0)
    stage2_block_n = _select_a8w4_stage2_block_n(M) if combine_topk else 64
    stage2_num_warps = _A8W4_STAGE2_NUM_WARPS
    routed_stage2_programs = M * triton.cdiv(N, stage2_block_n)
    if not combine_topk:
        routed_stage2_programs *= TOPK
    shared_block_n = 4
    num_shared_pid_n = triton.cdiv(7168, shared_block_n)
    _warp_decode_stage2_fp8_mxfp4_kernel[(routed_stage2_programs,)](
        inter,
        w2_raw,
        w2_scale,
        topk_ids,
        topk_weights,
        stage2_out,
        M,
        N,
        n_phys_w2,
        i_dim,
        inter.stride(0),
        inter.stride(1),
        w2_strides[0],
        w2_strides[1],
        w2_strides[2],
        w2_scale.stride(0),
        w2_scale.stride(-2),
        w2_scale.stride(-1),
        stage2_stride_om,
        stage2_out.stride(1),
        0,
        inter_scale,
        dummy_bias,
        I_PACKED=i_dim // 2,
        TOPK=TOPK,
        BLOCK_K=128,
        BLOCK_N=stage2_block_n,
        M_DUP=1,
        W_LAYOUT=w_layout,
        HAS_BIAS=False,
        SPLIT_K=1,
        ROUND_TOPK_PARTIALS=combine_topk,
        SPLIT_TOPK=not combine_topk,
        EXPERT_START=expert_start,
        NUM_LOCAL_EXPERTS=num_local_experts,
        num_warps=stage2_num_warps,
    )
    if combine_topk:
        return out
    if defer_topk_reduce and not fuse_shared_down:
        return stage2_out

    partial = stage2_out
    reduce_block_n = 256
    reduce_programs = M * triton.cdiv(N, reduce_block_n)
    reduce_grid = reduce_programs + (M * num_shared_pid_n if fuse_shared_down else 0)
    reduce = (
        _moe_partial_reduce_shared
        if fuse_shared_down
        else gluon_mxfp4_moe_stage2_reduce_kernel
    )
    reduce[(reduce_grid,)](
        partial,
        out,
        *((shared_input, shared_weight, shared_out) if fuse_shared_down else ()),
        M,
        N,
        *(
            (partial.stride(0), TOPK * partial.stride(0))
            if fuse_shared_down
            else (TOPK * partial.stride(0), partial.stride(0))
        ),
        partial.stride(1),
        out.stride(0),
        out.stride(1),
        *(
            (
                shared_input.stride(0),
                shared_input.stride(1),
                shared_out.stride(0),
                shared_out.stride(1),
            )
            if fuse_shared_down
            else ()
        ),
        BLOCK_N=reduce_block_n,
        **(
            {
                "SPLIT_K": TOPK,
                "NUM_REDUCE_PROGRAMS": reduce_programs,
                "NUM_SHARED_PID_N": num_shared_pid_n,
                "SHARED_BLOCK_N": shared_block_n,
            }
            if fuse_shared_down
            else {"BLOCK_M": 1, "TOP_K": TOPK, "MASK_INVALID_ROUTES": False}
        ),
        num_warps=1,
    )
    if fuse_shared_down:
        return out, shared_out
    return out


def gluon_mxfp_fused_moe(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    w13_act_scale: torch.Tensor,
    w2_act_scale: torch.Tensor,
    top_k: int,
    w13_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    enable_warp_decode: bool = True,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_beta: float = 1.0,
) -> torch.Tensor:
    """Route + dispatch GEMM + SwiGLU + combine GEMM, all fused for the
    gluon mxfp4 / fp8-activation path.

    Inputs:
        hidden_states: ``(n_tokens, hidden)`` activation in bf16/fp16.
        router_logits: ``(n_tokens, num_experts)`` raw router logits.
        w13_weight, w2_weight: gluon-swizzled MXFP4 expert weights
            (``RaggedTensorMetadata``-compatible wrapped tensors).
        w13_bias, w2_bias: optional float32 expert biases.
        w13_mx_scale, w2_mx_scale: gluon-swizzled MXFP4 expert weight
            scales for the two GEMMs.
        w13_act_scale, w2_act_scale: per-tensor FP8 activation scales
            for the two GEMMs.
        out_dtype: output dtype for the final combine output.
        top_k: routing top_k.
        swiglu_alpha / swiglu_limit: SwiGLU activation parameters.

        enable_warp_decode: Whether to try the gfx950 small-M warp-decode path.
    """
    x_fp8 = fp8_quantize(hidden_states, w13_act_scale)

    n_tokens = router_logits.shape[0]
    use_medium_decode = int(n_tokens) in (8, 16)

    # Warp-decode small-M MoE is only the fastest path for M<=4. M=8/16
    # intentionally falls through to the medium-decode direct path below.
    # It self-guards (returns None) for any shape it does not cover; the
    # tokenspeed-kernel registration wrapper owns the environment/platform gate.
    if enable_warp_decode:
        out = _gluon_mxfp4_fp8_warp_decode_moe(
            x_fp8,
            router_logits,
            w13_weight,
            w2_weight,
            w13_bias=w13_bias,
            w2_bias=w2_bias,
            w13_mx_scale=w13_mx_scale,
            w2_mx_scale=w2_mx_scale,
            w13_act_scale=w13_act_scale,
            w2_act_scale=w2_act_scale,
            out_dtype=out_dtype,
            top_k=top_k,
            swiglu_alpha=swiglu_alpha,
            swiglu_limit=swiglu_limit,
            swiglu_beta=swiglu_beta,
        )
        if out is not None:
            return out

    # Decode-small GPT-OSS routing is launch-overhead dominated. Prefer the
    # single-kernel Gluon route when both M<=16 and G=M*top_k stays within
    # the rank-tile bound; fall back for larger/unsupported route shapes.
    if n_tokens <= SMALLM_MAX_M and gluon_route_supported(
        router_logits, top_k, router_logits.dtype
    ):
        ragged_metadata, gather_indx, scatter_indx, gate_scal = gluon_fused_route(
            router_logits,
            top_k,
            dtype=router_logits.dtype,
        )
    else:
        ragged_metadata, gather_indx, scatter_indx, gate_scal = default_route(
            router_logits,
            top_k,
            dtype=router_logits.dtype,
        )

    act = _swiglu_activation(swiglu_alpha, swiglu_limit, swiglu_beta)

    gemm1_input = x_fp8

    intermediate_cache = gluon_mxfp_ragged_matmul(
        gemm1_input,
        w13_weight,
        w13_bias,
        w_mx_scale=w13_mx_scale,
        x_global_scale=w13_act_scale,
        out_dtype=out_dtype,
        a_ragged_metadata=ragged_metadata,
        gather_indx=gather_indx,
        fused_activation=act,
        out_quant_scale=w2_act_scale,
        prefer_unshuffled_w=use_medium_decode,
    )

    gemm2_input = intermediate_cache

    return gluon_mxfp_ragged_matmul(
        gemm2_input,
        w2_weight,
        w2_bias,
        w_mx_scale=w2_mx_scale,
        x_global_scale=w2_act_scale,
        out_dtype=out_dtype,
        a_ragged_metadata=ragged_metadata,
        scatter_indx=scatter_indx,
        gammas=gate_scal,
        n_tokens=n_tokens,
        n_expts_act=top_k,
        prefer_unshuffled_w=use_medium_decode,
    )


# Largest route capacity whose stage 1 groups the routes itself. Measured on
# MI350X, EP4, served-like routing in graph replay: up to 128 rows the extra
# grouping launch costs more than it saves; at 144-256 rows grouping once
# ahead of stage 1 is faster.
_STAGE1_GROUPING_MAX_ROWS = 128


def _can_load_scale_pairs(scale: torch.Tensor) -> bool:
    """Check word alignment of the swizzled expert and column panels."""
    return (
        scale.stride(1) == 1
        and scale.stride(2) % 4 == 0
        and scale.stride(0) % 4 == 0
        and scale.data_ptr() % 4 == 0
    )


def _launch_mxfp4_route_tiles(
    q_hidden: torch.Tensor,
    q_hidden_scale: torch.Tensor,
    w13_runtime: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_runtime: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    q_inter: torch.Tensor,
    q_inter_scale: torch.Tensor,
    out: torch.Tensor | None,
    *,
    expert_start: int,
    top_k: int,
    config: _RouteTileConfig,
    stage2_programs: int,
    stage2_single_round_jobs: int,
) -> tuple[torch.Tensor, None, torch.Tensor]:
    """Run the route-tiled A4W4 experts and return deferred token/slot rows.

    Args:
        q_hidden, q_hidden_scale: Packed E2M1 rows and CDNA4-swizzled scales.
        w13_runtime, w13_scale, w2_runtime, w2_scale: gdot128-shuffled local
            expert weights and swizzled scales.
        topk_ids: Contiguous int32 global expert IDs ``[tokens, top_k]``.
        q_inter, q_inter_scale: Token/slot-order intermediate scratch.
        out: Optional BF16 ``[tokens * top_k, hidden]`` destination.
        expert_start: First global expert ID owned by these weights.
        top_k: Routes per token.
        config: Schedule from ``_select_route_tile_config``.
        stage2_programs: Stage 2's persistent programs.
        stage2_single_round_jobs: Up to this many stage-2 jobs every job gets
            its own program (``_select_route_tile_stage2_single_round_jobs``;
            0 keeps the persistent programs). The job count is only known on
            the device, so stage 2 launches enough programs for both.

    Returns:
        Unweighted route rows, no bias, and the route map (``-1`` marks routes
        of other ranks, whose rows are left undefined).
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage1 import (
        gluon_mxfp4_moe_route_groups_gfx950,
        gluon_mxfp4_moe_stage1_route_tiles_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage2 import (
        gluon_mxfp4_moe_stage2_route_tiles_gfx950,
    )

    n_tokens = int(topk_ids.shape[0])
    hidden_dim = int(q_hidden.shape[1]) * 2
    inter_dim = int(q_inter.shape[1]) * 2
    out_dim = int(getattr(w2_runtime, "original_n", int(w2_runtime.shape[2])))
    device = q_hidden.device
    if out is None:
        out = torch.empty(
            (n_tokens * top_k, out_dim), dtype=torch.bfloat16, device=device
        )
    expanded_idx = torch.empty((n_tokens * top_k,), dtype=torch.int32, device=device)
    num_local_experts = int(w13_runtime.shape[0])
    block_m = config.block_m
    max_rows = config.route_capacity
    if n_tokens > max_rows:
        raise ValueError(
            "gluon_mxfp4_moe_stage1_route_tiles_gfx950: grouping routes from "
            f"top-k IDs needs at most {max_rows} rows, got {n_tokens}"
        )
    # Stage 1 groups the routes by expert from the top-k IDs, block_m routes
    # a group, writes the route map and writes the grouping for stage 2.
    # Results retain token/slot order.
    group_count = torch.empty(1, dtype=torch.int32, device=device)
    # An expert holds at most max_rows routes, so max_rows // block_m groups.
    plan_descriptors = torch.empty(
        (num_local_experts * (max_rows // block_m), 3), dtype=torch.int32, device=device
    )
    plan_routes = torch.empty(
        plan_descriptors.shape[0] * block_m, dtype=torch.int32, device=device
    )
    # Every stage 1 program groups the routes itself up to a route capacity
    # of _STAGE1_GROUPING_MAX_ROWS; past it, that grouping (a histogram and a
    # rank scan over capacity x top-k routes in each of its jobs) costs more
    # than grouping once in a separate launch that stage 1 then reads.
    pregrouped = max_rows > _STAGE1_GROUPING_MAX_ROWS
    if pregrouped:
        # Every grouping program ranks all routes itself, so the grid stays at
        # one program a CU (256 on MI350X / MI355X) and strides over groups.
        gluon_mxfp4_moe_route_groups_gfx950[(min(256, plan_descriptors.shape[0]),)](
            topk_ids,
            expanded_idx,
            group_count,
            plan_routes,
            plan_descriptors,
            n_tokens,
            EXPERT_START=expert_start,
            NUM_EXPERTS=num_local_experts,
            TOPK=top_k,
            MAX_ROWS=max_rows,
            BLOCK_M=block_m,
            num_warps=4,
        )
    pair_scales = config.stage1.pair_scales and _can_load_scale_pairs(w13_scale)
    single_job = config.single_job and pair_scales
    programs = 2048
    if single_job:
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
            _max_padded_route_capacity,
        )

        max_rows_padded = _max_padded_route_capacity(
            n_tokens * top_k, num_local_experts, block_m
        )
        max_groups = max_rows_padded // block_m
        programs = max_groups * (2 * inter_dim // config.stage1.block_n)
    gluon_mxfp4_moe_stage1_route_tiles_gfx950[(programs,)](
        q_hidden,
        q_hidden_scale,
        w13_runtime,
        w13_scale,
        topk_ids,
        expanded_idx,
        group_count,
        plan_routes,
        plan_descriptors,
        q_inter,
        q_inter_scale,
        n_tokens,
        HIDDEN=hidden_dim,
        INTERMEDIATE=inter_dim,
        TOPK=top_k,
        X_ROW=q_hidden.stride(0),
        XS0=q_hidden_scale.stride(0),
        XS1=q_hidden_scale.stride(1),
        WE=w13_runtime.stride(0),
        SE=w13_scale.stride(0),
        SS0=w13_scale.stride(1),
        SS1=w13_scale.stride(2),
        OS0=q_inter_scale.stride(0),
        OS1=q_inter_scale.stride(1),
        BLOCK_N=config.stage1.block_n,
        BLOCK_K=config.stage1.block_k,
        BLOCK_M=block_m,
        PREFETCH_TILES=config.stage1.prefetch_tiles,
        CACHE_REPEATED=config.cache_repeated,
        EXPERT_START=expert_start,
        NUM_EXPERTS=num_local_experts,
        MAX_ROWS=max_rows,
        PREGROUPED=pregrouped,
        PAIR_SCALES=pair_scales,
        SINGLE_JOB=single_job,
        PACK_MEMBERS=config.pack_members,
        num_warps=config.stage1.num_warps,
    )
    gluon_mxfp4_moe_stage2_route_tiles_gfx950[
        (max(stage2_programs, stage2_single_round_jobs),)
    ](
        q_inter,
        q_inter_scale,
        w2_runtime,
        w2_scale,
        plan_routes,
        plan_descriptors,
        group_count,
        plan_descriptors.shape[0],
        out,
        INTERMEDIATE=inter_dim,
        OUTPUT=out_dim,
        XS0=q_inter_scale.stride(0),
        XS1=q_inter_scale.stride(1),
        WE=w2_runtime.stride(0),
        SE=w2_scale.stride(0),
        SS0=w2_scale.stride(1),
        SS1=w2_scale.stride(2),
        BLOCK_N=config.stage2.block_n,
        BLOCK_K=config.stage2.block_k,
        BLOCK_M=block_m,
        PREFETCH_TILES=config.stage2.prefetch_tiles,
        PERSISTENT_PROGRAMS=stage2_programs,
        SINGLE_ROUND_JOBS=stage2_single_round_jobs,
        PAIR_SCALES=config.stage2.pair_scales and _can_load_scale_pairs(w2_scale),
        num_warps=config.stage2.num_warps,
    )
    return out, None, expanded_idx


def _maybe_precomputed_mxfp4_direct_mfma_decode(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    top_k: int,
    w13_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    max_m: int,
    route_tile_max_m: int,
    precomputed_topk_weights: torch.Tensor | None,
    precomputed_topk_ids: torch.Tensor | None,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_beta: float,
    expert_start: int,
    global_num_experts: int | None,
    do_finalize: bool,
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor] | None:
    """Select direct or route-tiled MFMA with token/slot intermediates.

    ``max_m`` bounds direct execution; ``route_tile_max_m`` caps the
    route-tiled schedule, whose rows and tiles come from
    ``_select_route_tile_config``. Both reuse gdot128-shuffled weights/scales
    and preserve the per-route gate/up, SwiGLU, quantization and W2 order.
    """
    n_tokens, hidden_dim, device, input_dtype = _mxfp4_input_metadata(hidden_states)
    direct_max_m = _DIRECT_DECODE_MAX_M if do_finalize else max_m
    probe_max_m = max(min(max_m, direct_max_m), route_tile_max_m)
    if do_finalize:
        probe_max_m = max(probe_max_m, max(_SLOT_PARALLEL_DIRECT_DECODE_MAX_M.values()))
    if (
        precomputed_topk_weights is None
        or precomputed_topk_ids is None
        or n_tokens <= 0
        or n_tokens > probe_max_m
        or input_dtype != torch.bfloat16
        or out_dtype != torch.bfloat16
        or w13_bias is not None
        or w2_bias is not None
        or precomputed_topk_ids.ndim != 2
        or precomputed_topk_weights.shape != precomputed_topk_ids.shape
        or int(precomputed_topk_ids.shape[0]) != n_tokens
        or int(precomputed_topk_ids.shape[1]) != top_k
        or (
            out is not None
            and (
                out.shape
                != (
                    (n_tokens, hidden_dim)
                    if do_finalize
                    else (n_tokens * top_k, hidden_dim)
                )
                or out.dtype != out_dtype
                or out.device != device
                or not out.is_contiguous()
            )
        )
    ):
        return None

    w13_runtime = _extract_gluon_raw_w(w13_weight)
    w2_runtime = _extract_gluon_raw_w(w2_weight)
    w13_scale = _extract_gluon_raw_s(w13_mx_scale)
    w2_scale = _extract_gluon_raw_s(w2_mx_scale)
    if (
        not isinstance(w13_runtime, torch.Tensor)
        or not isinstance(w2_runtime, torch.Tensor)
        or not isinstance(w13_scale, torch.Tensor)
        or not isinstance(w2_scale, torch.Tensor)
        or w13_runtime.dtype != torch.uint8
        or w2_runtime.dtype != torch.uint8
        or w13_scale.dtype != torch.uint8
        or w2_scale.dtype != torch.uint8
        or w13_runtime.ndim != 3
        or w2_runtime.ndim != 3
    ):
        return None
    if (
        not bool(getattr(w13_runtime, "is_shuffled_for_gluon_dot", False))
        or not bool(getattr(w2_runtime, "is_shuffled_for_gluon_dot", False))
        or int(getattr(w13_runtime, "gluon_dot_block_k_pk", 0)) != 128
        or int(getattr(w13_runtime, "gluon_dot_block_n", 0)) != 128
        or int(getattr(w2_runtime, "gluon_dot_block_k_pk", 0)) != 128
        or int(getattr(w2_runtime, "gluon_dot_block_n", 0)) != 128
        or w13_scale.stride(-2) != 1
        or w2_scale.stride(-2) != 1
    ):
        return None

    if hidden_dim % MXFP4_BLOCK != 0:
        return None
    w13_k_pk = int(getattr(w13_runtime, "original_k_pk", int(w13_runtime.shape[1])))
    if w13_k_pk * 2 != hidden_dim:
        return None
    inter_dim = int(w13_runtime.shape[2]) // 2
    if int(w13_runtime.shape[2]) != 2 * inter_dim or inter_dim % MXFP4_BLOCK != 0:
        return None
    w2_k_pk = int(getattr(w2_runtime, "original_k_pk", int(w2_runtime.shape[1])))
    out_dim = int(getattr(w2_runtime, "original_n", int(w2_runtime.shape[2])))
    if w2_k_pk * 2 != inter_dim or out_dim != hidden_dim:
        return None

    local_experts = int(w13_runtime.shape[0])
    is_ep_deferred = not do_finalize and (
        global_num_experts == 4 * local_experts
        or (
            global_num_experts == 256
            and local_experts == 32
            and hidden_dim == inter_dim == out_dim == 4096
            and top_k == 8
        )
    )
    route_tile_config = (
        _select_route_tile_config(
            n_tokens,
            hidden_dim=hidden_dim,
            inter_dim=inter_dim,
            num_local_experts=local_experts,
            num_experts=global_num_experts,
            top_k=top_k,
        )
        if not do_finalize
        and global_num_experts is not None
        and n_tokens <= route_tile_max_m
        else None
    )
    use_route_tiles = (
        route_tile_config is not None
        and int(w2_runtime.shape[2]) == out_dim
        and swiglu_alpha == 1.0
        and swiglu_limit == 0.0
        and swiglu_beta == 0.0
        and precomputed_topk_ids.is_contiguous()
    )
    slot_parallel = do_finalize and n_tokens <= _SLOT_PARALLEL_DIRECT_DECODE_MAX_M.get(
        (hidden_dim, inter_dim, global_num_experts, top_k), 0
    )
    if (
        n_tokens > min(max_m, direct_max_m)
        and not use_route_tiles
        and not slot_parallel
    ):
        return None

    topk_ids = (
        precomputed_topk_ids
        if precomputed_topk_ids.dtype == torch.int32
        else precomputed_topk_ids.to(torch.int32)
    )
    topk_weights = (
        precomputed_topk_weights
        if precomputed_topk_weights.dtype == torch.float32
        else precomputed_topk_weights.to(torch.float32)
    )

    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage1 import (
        invoke_stage1_mxfp4_mfma_decode_gluon,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage2 import (
        invoke_stage2_mxfp4_mfma_decode_gluon,
    )

    q_hidden, q_hidden_scale = _resolve_mxfp4_activation(
        hidden_states,
        x_quantized,
    )
    q_inter = torch.empty(
        (n_tokens * top_k, inter_dim // 2),
        dtype=torch.uint8,
        device=device,
    )
    q_inter_scale = empty_swizzled_cdna4_mxfp4_scale(
        n_tokens * top_k,
        inter_dim // 32,
        device=device,
    )
    if use_route_tiles:
        assert route_tile_config is not None
        return _launch_mxfp4_route_tiles(
            q_hidden,
            q_hidden_scale,
            w13_runtime,
            w13_scale,
            w2_runtime,
            w2_scale,
            topk_ids,
            q_inter,
            q_inter_scale,
            out,
            expert_start=expert_start,
            top_k=top_k,
            config=route_tile_config,
            # Stage 2 still strides over the device-side group count.
            stage2_programs=2048,
            stage2_single_round_jobs=_select_route_tile_stage2_single_round_jobs(
                n_tokens,
                hidden_dim=hidden_dim,
                inter_dim=inter_dim,
                num_local_experts=local_experts,
                num_experts=global_num_experts,
                top_k=top_k,
            ),
        )

    stage1_block_n = 64
    invoke_stage1_mxfp4_mfma_decode_gluon(
        q_hidden,
        q_hidden_scale,
        w13_runtime,
        w13_scale,
        topk_ids,
        q_inter,
        top_k,
        expert_start,
        q_inter_scale,
        prefetch_tiles=_select_direct_stage1_prefetch_tiles(
            hidden_dim=hidden_dim,
            inter_dim=inter_dim,
            num_local_experts=local_experts,
            num_experts=global_num_experts,
            top_k=top_k,
        ),
        BLOCK_N=stage1_block_n,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
    )
    if out is None:
        output_shape = (
            (n_tokens, out_dim) if do_finalize else (n_tokens * top_k, out_dim)
        )
        out = torch.empty(output_shape, dtype=out_dtype, device=device)
    stage2_block_n, stage2_block_k = _select_direct_stage2_tiles(
        n_tokens,
        ep_deferred=is_ep_deferred,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_local_experts=local_experts,
        num_experts=global_num_experts,
        top_k=top_k,
    )
    if slot_parallel:
        stage2_block_n = 32 if n_tokens >= 12 else 16
    stage2_pipeline_k = not is_ep_deferred
    expanded_idx = (
        None
        if do_finalize
        else torch.empty((n_tokens * top_k,), dtype=torch.int32, device=device)
    )
    invoke_stage2_mxfp4_mfma_decode_gluon(
        q_inter,
        q_inter_scale,
        w2_runtime,
        w2_scale,
        topk_ids,
        topk_weights,
        out,
        top_k,
        expert_start,
        do_finalize,
        expanded_idx,
        BLOCK_N=stage2_block_n,
        BLOCK_K=stage2_block_k,
        PIPELINE_K=stage2_pipeline_k,
        SLOT_PARALLEL=slot_parallel,
    )
    if not do_finalize:
        assert expanded_idx is not None
        return out, None, expanded_idx
    return out


def _maybe_precomputed_mxfp4_mfma_decode(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    top_k: int,
    w13_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    max_m: int,
    precomputed_topk_weights: torch.Tensor | None,
    precomputed_topk_ids: torch.Tensor | None,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_beta: float,
    min_m: int = _PRECOMPUTED_MFMA_MIN_M,
) -> torch.Tensor | None:
    """Precomputed top-k dynamic MXFP4-activation decode path.

    This covers the M=4/8 regime where the BF16-activation scalar decode path
    is dominated by global-load waits, while the reference MXFP4xMXFP4 MFMA path is
    faster once routing/top-k has already been computed by the caller.
    """
    n_tokens = int(hidden_states.shape[0])
    if (
        precomputed_topk_weights is None
        or precomputed_topk_ids is None
        or n_tokens < min_m
        or n_tokens > max_m
        or hidden_states.dtype != torch.bfloat16
        or out_dtype != torch.bfloat16
        or w13_bias is not None
        or w2_bias is not None
        or top_k != int(precomputed_topk_ids.shape[1])
    ):
        return None

    topk_ids = (
        precomputed_topk_ids
        if precomputed_topk_ids.dtype == torch.int32
        else precomputed_topk_ids.to(torch.int32)
    )
    topk_weights = (
        precomputed_topk_weights
        if precomputed_topk_weights.dtype == torch.float32
        else precomputed_topk_weights.to(torch.float32)
    )

    w13_runtime = _extract_gluon_raw_w(w13_weight)
    w2_runtime = _extract_gluon_raw_w(w2_weight)
    w13_scale = _extract_gluon_raw_s(w13_mx_scale)
    w2_scale = _extract_gluon_raw_s(w2_mx_scale)
    if (
        not isinstance(w13_runtime, torch.Tensor)
        or not isinstance(w2_runtime, torch.Tensor)
        or not isinstance(w13_scale, torch.Tensor)
        or not isinstance(w2_scale, torch.Tensor)
        or w13_runtime.dtype != torch.uint8
        or w2_runtime.dtype != torch.uint8
        or w13_scale.dtype != torch.uint8
        or w2_scale.dtype != torch.uint8
        or w13_runtime.ndim != 3
        or w2_runtime.ndim != 3
    ):
        return None
    if (
        not bool(getattr(w13_runtime, "is_shuffled_for_gluon_dot", False))
        or not bool(getattr(w2_runtime, "is_shuffled_for_gluon_dot", False))
        or int(getattr(w13_runtime, "gluon_dot_block_k_pk", 0)) != 128
        or int(getattr(w13_runtime, "gluon_dot_block_n", 0)) != 128
        or int(getattr(w2_runtime, "gluon_dot_block_k_pk", 0)) != 128
        or int(getattr(w2_runtime, "gluon_dot_block_n", 0)) != 128
        or w13_scale.stride(-2) != 1
        or w2_scale.stride(-2) != 1
    ):
        return None

    hidden_dim = int(hidden_states.shape[1])
    w13_k_pk = int(getattr(w13_runtime, "original_k_pk", int(w13_runtime.shape[1])))
    if w13_k_pk * 2 != hidden_dim:
        return None
    inter_dim = int(w13_runtime.shape[2]) // 2
    w2_k_pk = int(getattr(w2_runtime, "original_k_pk", int(w2_runtime.shape[1])))
    out_dim = int(getattr(w2_runtime, "original_n", int(w2_runtime.shape[2])))
    if w2_k_pk * 2 != inter_dim or out_dim != hidden_dim:
        return None
    if not gluon_precomputed_topk_route_supported(
        topk_weights,
        topk_ids,
        num_experts=int(w13_runtime.shape[0]),
        dtype=router_logits.dtype,
    ):
        return None

    use_flat_m1_route = n_tokens == 1
    if use_flat_m1_route:
        ragged_metadata, gather_indx, scatter_indx, gate_scal = (
            gluon_precomputed_topk_flat_m1_route(
                topk_weights,
                topk_ids,
                num_experts=int(w13_runtime.shape[0]),
                dtype=router_logits.dtype,
            )
        )
        x_scale_ragged_padded = False
    else:
        ragged_metadata, gather_indx, scatter_indx, gate_scal = (
            gluon_precomputed_topk_fused_route(
                topk_weights,
                topk_ids,
                num_experts=int(w13_runtime.shape[0]),
                dtype=router_logits.dtype,
            )
        )
        x_scale_ragged_padded = True
    tiny_m_matmul_kwargs = (
        {
            "block_m": 64,
            "block_n": 128,
            "block_k": 256,
            "use_slice_n": False,
        }
        if n_tokens <= 2
        else {}
    )
    gemm1_input, gemm1_scale = _quantize_mxfp4_activation(
        hidden_states,
        gather_indx=gather_indx,
        ragged_metadata=ragged_metadata if x_scale_ragged_padded else None,
    )
    act = _swiglu_activation(swiglu_alpha, swiglu_limit, swiglu_beta)
    intermediate_cache = gluon_mxfp_ragged_matmul(
        gemm1_input,
        w13_runtime,
        None,
        w_mx_scale=w13_scale,
        x_mx_scale=gemm1_scale,
        x_format="e2m1",
        out_dtype=out_dtype,
        a_ragged_metadata=ragged_metadata,
        fused_activation=act,
        x_scale_ragged_padded=x_scale_ragged_padded,
        **tiny_m_matmul_kwargs,
    )
    gemm2_input, gemm2_scale = _quantize_mxfp4_activation(
        intermediate_cache,
        ragged_metadata=ragged_metadata if x_scale_ragged_padded else None,
    )
    return gluon_mxfp_ragged_matmul(
        gemm2_input,
        w2_runtime,
        None,
        w_mx_scale=w2_scale,
        x_mx_scale=gemm2_scale,
        x_format="e2m1",
        out_dtype=out_dtype,
        a_ragged_metadata=ragged_metadata,
        scatter_indx=scatter_indx,
        gammas=gate_scal,
        n_tokens=n_tokens,
        n_expts_act=top_k,
        x_scale_ragged_padded=x_scale_ragged_padded,
        **tiny_m_matmul_kwargs,
    )


def _maybe_route_owned_mxfp4_mfma_decode(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    top_k: int,
    correction_bias: torch.Tensor | None,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    routing_method_type: int,
    w13_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    max_m: int,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_beta: float,
    allow_generic_fallback: bool = True,
) -> torch.Tensor | None:
    """Route-owned MXFP4xMXFP4 decode for tiny batches without precomputed top-k.

    Computes top-k in Gluon (softmax or sigmoid-bias) directly from the router
    logits, then prefers the direct top-k MXFP4xMXFP4 decode path. When
    ``allow_generic_fallback`` is set it falls back to the generic ragged MFMA;
    otherwise it returns ``None`` so the caller's own generic path takes over.
    """
    n_tokens = int(router_logits.shape[0])
    if n_tokens < _ROUTE_OWNED_MIN_M or n_tokens > max_m:
        return None
    if not gluon_route_supported(router_logits, top_k, router_logits.dtype):
        return None

    method = int(routing_method_type)
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (
        invoke_sigmoid_bias_topk_route_gluon,
        invoke_softmax_topk_route_gluon,
    )

    if method == _ROUTING_METHOD_RENORMALIZE:
        return None
    if correction_bias is not None and n_group == 1 and topk_group == 1:
        topk_ids, topk_weights = invoke_sigmoid_bias_topk_route_gluon(
            router_logits,
            correction_bias,
            top_k,
            routed_scaling_factor=routed_scaling_factor,
            normalize_topk_weights=normalize_topk_weights,
        )
    elif method == 0:
        # Global softmax, optionally with a choice bias. Grouped softmax only
        # degenerates to this when there is exactly one group.
        if n_group not in (0, 1) or topk_group not in (0, 1):
            return None
        if correction_bias is not None and (n_group != 0 or topk_group != 0):
            return None
        # Scaling-semantics guard. For the grouped-one-group config
        # (n_group == topk_group == 1) the generic path routes through
        # ``default_grouped_route`` -> ``_grouped_topk_reference``, which does
        # NOT apply ``routed_scaling_factor`` when weights are left unnormalized
        # (scale_when_unnormalized=False). ``invoke_softmax_topk_route_gluon``
        # always multiplies by ROUTED_SCALING_FACTOR, so those two disagree by
        # exactly ``routed_scaling_factor`` for unnormalized weights. Defer that
        # case to the generic path so results are unchanged. (The non-grouped
        # n_group==topk_group==0 case uses default_scaled_route ->
        # _softmax_topk_reference with scale_when_unnormalized=True, which
        # matches the gluon kernel, so it is safe here.)
        uses_grouped = _uses_grouped_routing(n_group, topk_group)
        if (
            uses_grouped
            and not normalize_topk_weights
            and float(routed_scaling_factor) != 1.0
        ):
            return None
        topk_ids, topk_weights = invoke_softmax_topk_route_gluon(
            router_logits,
            top_k,
            correction_bias=correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            normalize_topk_weights=normalize_topk_weights,
        )
    else:
        return None

    out = _maybe_precomputed_mxfp4_direct_mfma_decode(
        hidden_states,
        w13_weight,
        w2_weight,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        top_k=top_k,
        w13_bias=w13_bias,
        w2_bias=w2_bias,
        out_dtype=out_dtype,
        max_m=max_m,
        route_tile_max_m=0,
        precomputed_topk_weights=topk_weights,
        precomputed_topk_ids=topk_ids,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
        do_finalize=True,
        expert_start=0,
        global_num_experts=None,
        x_quantized=None,
    )
    if out is not None:
        return out
    if not allow_generic_fallback:
        return None

    return _maybe_precomputed_mxfp4_mfma_decode(
        hidden_states,
        router_logits,
        w13_weight,
        w2_weight,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        top_k=top_k,
        w13_bias=w13_bias,
        w2_bias=w2_bias,
        out_dtype=out_dtype,
        max_m=max_m,
        precomputed_topk_weights=topk_weights,
        precomputed_topk_ids=topk_ids,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
        do_finalize=True,
        expert_start=0,
        global_num_experts=None,
    )


# Tuned default: rocprofv3 kernel-trace (real GPU time) shows package prefill
# beats the reference ragged path at every M >= 9 (1.03x-1.24x, bit-exact) on
# the Kimi shape, and the decode kernels own M <= 8. So package prefill is
# selected automatically for M >= this threshold (no env toggle).
_PACKAGE_PREFILL_MIN_M = 9
# Weight geometries whose row-dependent prefill variants are compiled.
_WARMED_SITU_PREFILL_GEOMETRIES: set[tuple] = set()


def _package_prefill_reduces(
    rows: int, *, activation_format: str, is_ep_shard: bool
) -> bool:
    """Whether the package's stage 2 writes partials for an FP32 reduction."""
    # EP ranks own few routes; TP E2M1 paired atomics beat partials through 2048 rows.
    if is_ep_shard:
        return False
    return rows > (2048 if activation_format == "e2m1" else 64)


def _package_fused_scale_routes(activation_format: str, routes: int) -> bool:
    """Whether BF16 input of ``routes`` routes takes the sorted-scale quantize.

    Decode-sized E2M1 calls, up to 8192 routes.
    """
    return activation_format == "e2m1" and 0 < routes <= 8192


def _package_single_chunk_sort(routes: int) -> bool:
    """Whether the staged sort runs as one chunk.

    The one-program histogram stays faster than the chunked sort through
    3072 routes.
    """
    return routes <= 3072


def _package_fuses_activation_scale(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    activation_format: str,
    routes: int,
) -> bool:
    """Whether one launch quantizes the tokens into sorted-route scales.

    Decode-sized E2M1 calls with BF16 input (_package_fused_scale_routes):
    the launch quantizes the tokens and writes their scales at every route's
    sorted slot, which the sort records.
    """
    return (
        x_quantized is None
        and not isinstance(hidden_states, tuple)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.stride(1) == 1
        and _package_fused_scale_routes(activation_format, routes)
    )


def _package_prefill_row_representatives(
    min_rows: int,
    max_rows: int,
    *,
    is_ep_shard: bool,
    activation_format: str,
    **config_args,
) -> tuple[int, ...]:
    """One row count per distinct package prefill compile variant.

    Tiles, weight cache policy, sorting mode, BF16 quantization with its one-chunk
    sort and histogram tile, and the stage-2 reduction follow the row count,
    and Triton keys runtime integers on divisibility by 16; any row count in
    ``[min_rows, max_rows]`` reuses one of the returned rows' binaries.
    """
    representatives = {}
    for rows in range(max(min_rows, _PACKAGE_PREFILL_MIN_M), max_rows + 1):
        routes = rows * config_args["top_k"]
        fused_scale = _package_fused_scale_routes(activation_format, routes)
        single_chunk = fused_scale and _package_single_chunk_sort(routes)
        variant = (
            _select_grouped_moe_config(
                rows, activation_format=activation_format, **config_args
            ),
            _package_prefill_reduces(
                rows, activation_format=activation_format, is_ep_shard=is_ep_shard
            ),
            rows % 16 == 0,
            fused_scale,
            single_chunk_histogram_tile(routes) if single_chunk else None,
        )
        representatives.setdefault(variant, rows)
    return tuple(sorted(representatives.values()))


def warm_gluon_mxfp4_situ_prefill_rows(
    w13_weight,
    w2_weight,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    top_k: int,
    situ_beta: float,
    situ_linear_beta: float,
    max_rows: int,
    expert_start: int = 0,
    global_num_experts: int | None = None,
    prefill_activation_format: str = "e2m1",
) -> None:
    """Compile every row-dependent SiTU package prefill variant up to ``max_rows``.

    Runs the prefill once per representative row count, from BF16 rows and
    from packed E2M1 rows, with zero activations and round-robin routes. Each
    weight geometry is prepared once per process. Rows up to
    ``_SITU_WARP_DECODE_MAX_M`` take the warp decode, so a ``max_rows`` within
    it warms nothing and leaves the geometry unprepared.
    """
    if max_rows <= _SITU_WARP_DECODE_MAX_M:
        return
    operands = _package_prefill_operands(
        w13_weight, w2_weight, w13_mx_scale, w2_mx_scale
    )
    if operands is None:
        return
    package_w13, _, package_w2, package_w2_scale, _ = operands
    n_experts = int(package_w13.shape[0])
    hidden_dim = int(package_w13.shape[2]) * 2
    if global_num_experts is None:
        global_num_experts = n_experts
    geometry = (
        package_w13.device,
        tuple(package_w13.shape),
        tuple(package_w2.shape),
        top_k,
        float(situ_beta),
        float(situ_linear_beta),
        expert_start,
        global_num_experts,
        prefill_activation_format,
    )
    if geometry in _WARMED_SITU_PREFILL_GEOMETRIES:
        return
    rows_to_warm = _package_prefill_row_representatives(
        _SITU_WARP_DECODE_MAX_M + 1,
        max_rows,
        is_ep_shard=global_num_experts != n_experts or expert_start != 0,
        activation_format=prefill_activation_format,
        hidden_dim=hidden_dim,
        inter_dim=int(package_w13.shape[1]) // 2,
        stage2_k=_package_stage2_k(package_w2_scale),
        num_local_experts=n_experts,
        num_experts=global_num_experts,
        top_k=top_k,
        do_finalize=True,
        precomputed_routes=True,
        swiglu_args=(float(situ_beta), 0.0, 0.0),
        situ_linear_beta=float(situ_linear_beta),
    )
    device = package_w13.device
    for rows in rows_to_warm:
        hidden = torch.zeros((rows, hidden_dim), dtype=torch.bfloat16, device=device)
        ids = torch.arange(rows * top_k, dtype=torch.int32, device=device)
        ids = (ids % n_experts + expert_start).view(rows, top_k)
        weights = torch.full(
            (rows, top_k), 1.0 / top_k, dtype=torch.float32, device=device
        )
        inputs = [hidden]
        if prefill_activation_format == "e2m1":
            inputs.append(_quantize_mxfp4_activation(hidden))
        for x in inputs:
            gluon_mxfp4_fp8_precomputed_situ(
                x,
                weights,
                ids,
                w13_weight,
                w2_weight,
                w13_mx_scale=w13_mx_scale,
                w2_mx_scale=w2_mx_scale,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                expert_start=expert_start,
                global_num_experts=global_num_experts,
                prefill_activation_format=prefill_activation_format,
            )
    _WARMED_SITU_PREFILL_GEOMETRIES.add(geometry)


@dataclass
class SplitRoutePlan:
    """Produce the late half of each owner's routes on a second stream.

    The caller prepares a fresh plan for one deferred forward. The consumer
    reads only its half of each owner's rows from the canonical route buffer.
    Both passes write the same borrowed output, in disjoint row ranges.
    """

    rank: int
    rows: int
    stream: torch.cuda.Stream
    consume: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
    output: torch.Tensor | None = field(init=False, default=None)


def _maybe_gluon_package_mxfp4_prefill(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    router_logits: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    top_k: int,
    correction_bias: torch.Tensor | None,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    routing_method_type: int,
    precomputed_topk_weights: torch.Tensor | None,
    precomputed_topk_ids: torch.Tensor | None,
    out_dtype: torch.dtype,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_beta: float,
    do_finalize: bool,
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    prefer_wide: bool,
    split: SplitRoutePlan | None = None,
    situ_linear_beta: float | None = None,
    expert_start: int = 0,
    global_num_experts: int | None = None,
    out: torch.Tensor | None = None,
    deferred_out: torch.Tensor | None = None,
    force_reduce: bool | None = None,
    activation_format: str = "e2m1",
    out_addend: Callable[[torch.Tensor | None], torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor] | None:
    """Dispatch into the dedicated gfx950 block-ragged prefill package.

    The package supports E2M1 or E4M3 block-scaled activations with MXFP4
    weights. The block-aligned sort and both stage GEMMs are launched directly.
    ``expert_start`` lets an EP rank consume global route IDs while sorting only
    its contiguous local expert range.

    Selection is automatic: this returns ``None`` (so the caller falls back to
    the reference path) unless the batch is large enough
    (``M >= _PACKAGE_PREFILL_MIN_M``) and the weights are a gdot128 bank (the
    preprocessor attaches zero-copy aliases of its storage) or an N16 bank
    (viewed here, also without copying). N16 banks take E2M1 activations only.

    ``out_addend`` is ``gluon_mxfp_precomputed_mxfp4_fused_moe``'s: the
    atomic down GEMM adds onto the rows ``out_addend(out)`` leaves in the
    caller's ``out``; a reducing down GEMM, or an ``out`` the sort does not
    take, gets ``out_addend(None)`` added afterwards.
    """
    n_tokens, hidden_dim, device, _ = _mxfp4_input_metadata(hidden_states)
    if n_tokens < _PACKAGE_PREFILL_MIN_M:
        return None
    if out_dtype != torch.bfloat16:
        return None
    if activation_format not in ("e2m1", "e4m3"):
        raise ValueError(
            "package prefill activation_format must be e2m1 or e4m3, "
            f"got {activation_format}"
        )
    prequantized = x_quantized is not None or isinstance(hidden_states, tuple)
    if prequantized and activation_format != "e2m1":
        raise ValueError("prequantized package input must use the E2M1 format")
    operands = _package_prefill_operands(
        w13_weight, w2_weight, w13_mx_scale, w2_mx_scale
    )
    if operands is None:
        return None
    package_w13, package_w13_scale, package_w2, package_w2_scale, b_layout = operands
    if b_layout == B_LAYOUT_N16.value and activation_format != "e2m1":
        raise ValueError("N16 expert banks take E2M1 prefill activations only")

    topk_weights = precomputed_topk_weights
    topk_ids = precomputed_topk_ids
    if topk_weights is None or topk_ids is None:
        method = int(routing_method_type)
        if method == _ROUTING_METHOD_RENORMALIZE:
            topk_logits, topk_ids = _stable_topk_smaller_index(
                router_logits, k=top_k, dim=-1, sorted=True
            )
            topk_weights = topk_logits.exp()
            topk_weights = _normalize_route_weights(
                topk_weights,
                normalize_topk_weights=normalize_topk_weights,
                routed_scaling_factor=1.0,
                scale_when_unnormalized=False,
            )
            topk_weights = topk_weights.to(torch.float32)
            topk_ids = topk_ids.to(torch.int32)
        elif _uses_grouped_routing(n_group, topk_group):
            if correction_bias is None:
                topk_weights, topk_ids = _grouped_topk_reference(
                    router_logits,
                    top_k,
                    n_group=n_group,
                    topk_group=topk_group,
                    routed_scaling_factor=routed_scaling_factor,
                    normalize_topk_weights=normalize_topk_weights,
                )
            elif n_group == 1 and topk_group == 1:
                from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (
                    gluon_topk_route_supported,
                    invoke_sigmoid_bias_topk_route_gluon,
                )

                if gluon_topk_route_supported(router_logits, top_k):
                    topk_ids, topk_weights = invoke_sigmoid_bias_topk_route_gluon(
                        router_logits,
                        correction_bias,
                        top_k,
                        routed_scaling_factor=routed_scaling_factor,
                        normalize_topk_weights=normalize_topk_weights,
                    )
                else:
                    topk_weights, topk_ids = _biased_grouped_topk_reference(
                        router_logits,
                        correction_bias,
                        top_k,
                        n_group=n_group,
                        topk_group=topk_group,
                        routed_scaling_factor=routed_scaling_factor,
                        normalize_topk_weights=normalize_topk_weights,
                    )
            else:
                topk_weights, topk_ids = _biased_grouped_topk_reference(
                    router_logits,
                    correction_bias,
                    top_k,
                    n_group=n_group,
                    topk_group=topk_group,
                    routed_scaling_factor=routed_scaling_factor,
                    normalize_topk_weights=normalize_topk_weights,
                )
        elif _has_incomplete_grouped_routing(n_group, topk_group):
            return None
        else:
            topk_weights, topk_ids = _softmax_topk_reference(
                router_logits,
                top_k,
                correction_bias=correction_bias,
                routed_scaling_factor=routed_scaling_factor,
                normalize_topk_weights=normalize_topk_weights,
            )

    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    n_experts = int(package_w13.shape[0])
    if global_num_experts is None:
        global_num_experts = n_experts
    if (
        global_num_experts < n_experts
        or expert_start < 0
        or expert_start + n_experts > global_num_experts
    ):
        raise ValueError("local expert range exceeds global expert count")
    if force_reduce is None:
        force_reduce = _package_prefill_reduces(
            n_tokens,
            activation_format=activation_format,
            is_ep_shard=global_num_experts != n_experts or expert_start != 0,
        )
    inter_dim = int(package_w13.shape[1]) // 2
    if (
        int(package_w13.shape[1]) != 2 * inter_dim
        or int(package_w13.shape[2]) * 2 != hidden_dim
        or int(package_w2.shape[1]) != hidden_dim
        or int(package_w2.shape[2]) * 2 < inter_dim
    ):
        return None

    config = _select_grouped_moe_config(
        n_tokens,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        stage2_k=_package_stage2_k(package_w2_scale),
        num_local_experts=n_experts,
        num_experts=global_num_experts,
        top_k=top_k,
        activation_format=activation_format,
        do_finalize=do_finalize,
        precomputed_routes=(
            precomputed_topk_ids is not None and precomputed_topk_weights is not None
        ),
        swiglu_args=(swiglu_alpha, swiglu_limit, swiglu_beta),
        situ_linear_beta=situ_linear_beta,
    )
    fuse_scale = _package_fuses_activation_scale(
        hidden_states, x_quantized, activation_format, n_tokens * top_k
    )
    # The atomic stage 2 accumulates into out; the fused quantize zeroes it,
    # unless the addend is to fill it.
    accumulate = (
        out_addend is not None and out is not None and do_finalize and not force_reduce
    )
    zero_out = fuse_scale and do_finalize and not force_reduce and not accumulate
    # Scatter already knows which input slots this rank owns.
    local_route_map = None
    shape = (hidden_dim, inter_dim, n_experts, global_num_experts, top_k)
    if (
        not do_finalize
        and config.wide_tiles
        and b_layout == B_LAYOUT_GDOT128.value
        and prequantized
        and (prefer_wide or n_tokens in _LOCAL_ROUTE_MAP_ROWS.get(shape, ()))
    ):
        local_route_map = torch.empty(
            n_tokens * top_k, device=device, dtype=torch.int32
        )
    if split is not None and not (
        config.wide_tiles
        and config.block_m == 64
        and local_route_map is None
        and b_layout == B_LAYOUT_GDOT128.value
        and not fuse_scale
        and activation_format == "e2m1"
        and _package_stage2_k(package_w2_scale) == 4096
    ):
        split = None
    destination = out
    routes, q_inter, stage2_scale, out = _package_prefill_gate_up(
        hidden_states,
        x_quantized,
        topk_ids,
        topk_weights,
        package_w13,
        package_w13_scale,
        config,
        b_layout=b_layout,
        expert_start=expert_start,
        out_dtype=out_dtype,
        model_dim=hidden_dim,
        activation_format=activation_format,
        swiglu_args=(swiglu_alpha, swiglu_limit, swiglu_beta),
        situ_linear_beta=situ_linear_beta,
        intermediate=None,
        intermediate_scale=None,
        output_k=_package_stage2_k(package_w2_scale),
        deterministic_order=False,
        local_route_map=local_route_map,
        owner_rows=n_tokens // 4 if split is not None else None,
        out=out,
        fuse_scale=fuse_scale,
        zero_out=zero_out,
    )
    if _BETWEEN_PACKAGE_PREFILL_STAGES:
        _BETWEEN_PACKAGE_PREFILL_STAGES.pop()()
    accumulate = accumulate and out is destination
    if accumulate:
        out_addend(out)
    stage2_out = _package_prefill_down(
        q_inter,
        stage2_scale,
        routes,
        package_w2,
        package_w2_scale,
        out,
        b_layout=b_layout,
        deferred_out=deferred_out,
        do_finalize=do_finalize,
        force_reduce=force_reduce,
        # Deferred E2M1 consumers use expanded_idx to mask nonlocal routes.
        initialize_unowned_routes=do_finalize or activation_format != "e2m1",
        activation_format=activation_format,
        logical_k=inter_dim,
        out_initialized=zero_out or accumulate,
        weight_nt=config.weight_nt,
        owner_half=0 if split is not None else None,
    )
    if split is not None:
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (
            gluon_local_route_map,
        )

        # The side stream projects the remaining tiles from the gate/up output.
        # Both pulls stay on the main stream so the first exits before reuse.
        main = torch.cuda.current_stream(device)
        split.stream.wait_stream(main)
        local_route_map = gluon_local_route_map(topk_ids, expert_start, n_experts)
        try:
            with torch.cuda.stream(split.stream):
                _package_prefill_down(
                    q_inter,
                    stage2_scale,
                    routes,
                    package_w2,
                    package_w2_scale,
                    out,
                    b_layout=b_layout,
                    deferred_out=stage2_out,
                    do_finalize=do_finalize,
                    force_reduce=force_reduce,
                    initialize_unowned_routes=False,
                    activation_format=activation_format,
                    logical_k=inter_dim,
                    out_initialized=zero_out or accumulate,
                    weight_nt=config.weight_nt,
                    owner_half=1,
                )
            split.consume(stage2_out, local_route_map, 0)
        finally:
            # All side-stream operands belong to the main stream.
            main.wait_stream(split.stream)
        split.output = split.consume(stage2_out, local_route_map, 1)
    if out_addend is not None and not accumulate:
        out.add_(out_addend(None))
    if not do_finalize:
        if local_route_map is None:
            from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (
                gluon_local_route_map,
            )

            local_route_map = gluon_local_route_map(topk_ids, expert_start, n_experts)
        return stage2_out, None, local_route_map
    return out


class MXFP4SortedRoutes(NamedTuple):
    """Sorted route metadata both package prefill GEMMs consume.

    ``sorted_ids`` packs ``(slot << 24) | token`` per sorted row, with padding
    rows at token ``rows``; ``num_valid_ids[0]`` is the padded row extent on
    the device. ``block_m`` is the sort's per-expert padding, which both GEMMs
    tile by. ``wide_tiles`` is the grouped configuration's choice of the wide
    prefill tiles, which the down GEMM follows too.
    """

    sorted_ids: torch.Tensor
    sorted_weights: torch.Tensor
    sorted_expert_ids: torch.Tensor
    num_valid_ids: torch.Tensor
    block_m: int
    rows: int
    top_k: int
    wide_tiles: bool


def sorted_route_capacity(rows: int, num_experts: int, top_k: int) -> int:
    """Largest sorted row count a package prefill of ``rows`` tokens can produce."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
        _max_padded_route_capacity,
    )

    # Stage 2 accepts sort blocks of at most 128 rows.
    return _max_padded_route_capacity(rows * top_k, num_experts, 128)


def _package_prefill_gate_up(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    package_w13: torch.Tensor,
    package_w13_scale: torch.Tensor,
    config,
    *,
    b_layout: int,
    expert_start: int,
    out_dtype: torch.dtype,
    model_dim: int,
    activation_format: str,
    swiglu_args: tuple[float, float, float],
    situ_linear_beta: float | None,
    intermediate: torch.Tensor | None,
    intermediate_scale: torch.Tensor | None,
    output_k: int,
    deterministic_order: bool,
    local_route_map: torch.Tensor | None,
    out: torch.Tensor | None,
    fuse_scale: bool,
    zero_out: bool,
    owner_rows: int | None,
) -> tuple[MXFP4SortedRoutes, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort routes and run the gate/up GEMM into sorted block-scaled rows.

    ``b_layout`` names the W13 bank layout (``B_LAYOUT_*``). With
    ``fuse_scale`` (``_package_fuses_activation_scale``) one launch quantizes
    the tokens into sorted-route scales, and the sort runs as one chunk where
    ``_package_single_chunk_sort`` selects it; with ``zero_out`` that launch
    also zeroes ``out``. For prequantized inputs, ``local_route_map``
    asks the scatter to record each owned route's original input slot.
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
        gluon_moe_sorting,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage1 import (
        invoke_gluon_mxfp4_moe_stage1,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
        quantize_mxfp8_sorted_routes,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale import (
        gather_package_cdna4_scale,
    )

    n_tokens, hidden_dim, device, _ = _mxfp4_input_metadata(hidden_states)
    top_k = int(topk_ids.shape[1])
    n_experts = int(package_w13.shape[0])
    sort_block_m = config.block_m
    route_rank = (
        torch.empty((n_tokens * top_k,), dtype=torch.int32, device=device)
        if fuse_scale
        else None
    )
    # A single route chunk fuses the short-prefill histogram and prefix scan.
    # Larger prefills retain chunk ordering for the stage-1 activation gather.
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out = (
        gluon_moe_sorting(
            topk_ids,
            topk_weights,
            n_experts,
            model_dim,
            out_dtype,
            sort_block_m,
            owner_rows=owner_rows,
            use_minimum_route_chunks=config.use_minimum_route_chunks,
            runtime_rows=config.runtime_rows,
            deterministic_order=deterministic_order,
            expert_start=expert_start,
            out=out,
            single_chunk=(fuse_scale or local_route_map is not None)
            and _package_single_chunk_sort(n_tokens * top_k),
            route_rank=route_rank,
            local_route_map=local_route_map,
        )
    )

    # Stage 1 consumes route-sorted activations. E4M3 quantization gathers and
    # quantizes directly into that order; the existing E2M1 path preserves its
    # token-order quantize plus scale-gather contract.
    input_sorted = activation_format == "e4m3"
    if input_sorted:
        q_hidden, stage1_scale = quantize_mxfp8_sorted_routes(
            hidden_states,
            sorted_ids,
            num_valid_ids,
        )
    elif fuse_scale:
        q_hidden, stage1_scale = quantize_mxfp4_sorted_scale(
            hidden_states,
            route_rank,
            sorted_ids,
            num_valid_ids,
            top_k,
            out if zero_out else None,
        )
    else:
        q_hidden, q_hidden_scale = _resolve_mxfp4_activation(
            hidden_states,
            x_quantized,
        )
        stage1_scale = gather_package_cdna4_scale(
            q_hidden_scale,
            sorted_ids,
            source_rows=n_tokens,
            cols=hidden_dim,
            top_k=top_k,
            flatten_topk=False,
        )
    output_k_scale = output_k // MXFP4_BLOCK
    scale_rows = triton.cdiv(int(sorted_ids.shape[0]), 32) * 32
    # Stage 1 writes the activated intermediate directly in the selected
    # sorted block-scaled format, including the zero K-padding required by W2.
    inter_div = 1 if activation_format == "e4m3" else 2
    inter_dtype = torch.float8_e4m3fn if activation_format == "e4m3" else torch.uint8
    if intermediate is None:
        intermediate = torch.empty(
            (sorted_ids.shape[0], output_k // inter_div),
            dtype=inter_dtype,
            device=device,
        )
        intermediate_scale = torch.empty(
            (scale_rows, output_k_scale),
            dtype=torch.uint8,
            device=device,
        )
    else:
        # Reject before stage 1 writes a destination that may be shared memory.
        if (
            intermediate.shape[0] < sorted_ids.shape[0]
            or intermediate_scale.shape[0] < scale_rows
        ):
            raise ValueError(
                f"gate/up destination holds {intermediate.shape[0]} rows and "
                f"{intermediate_scale.shape[0]} scale rows; the sort needs "
                f"{sorted_ids.shape[0]} and {scale_rows}"
            )
        intermediate = intermediate[: sorted_ids.shape[0]]
        intermediate_scale = intermediate_scale[:scale_rows]
    swiglu_alpha, swiglu_limit, swiglu_beta = swiglu_args
    invoke_gluon_mxfp4_moe_stage1(
        q_hidden,
        package_w13.view(torch.uint8),
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        intermediate,
        top_k,
        w1_scale=package_w13_scale.view(torch.uint8),
        a1_scale=stage1_scale,
        block_m=sort_block_m,
        num_warps=config.stage1_num_warps,
        weight_nt=config.weight_nt,
        # A strided destination needs the general stores. Every TP rank
        # must still sort into the same blocks before gathering its slices.
        wide_tile=_stage1_wide_tile(
            config.wide_tiles and intermediate.stride(1) == 1,
            sort_block_m,
            hidden_dim,
            int(package_w13.shape[1]) // 2,
            activation_format,
            b_layout,
            input_sorted,
        ),
        b_preshuffled=True,
        b_layout=b_layout,
        swiglu_alpha=float(swiglu_alpha),
        swiglu_limit=float(swiglu_limit),
        swiglu_beta=float(swiglu_beta),
        situ_linear_beta=situ_linear_beta,
        output_sorted=True,
        output_quantized=True,
        out_scale=intermediate_scale,
        output_k=output_k,
        a_format=activation_format,
        output_format=activation_format,
        input_sorted=input_sorted,
        source_tokens=n_tokens,
    )
    routes = MXFP4SortedRoutes(
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        sort_block_m,
        n_tokens,
        top_k,
        config.wide_tiles,
    )
    return routes, intermediate, intermediate_scale, out


def _package_prefill_down(
    intermediate: torch.Tensor,
    intermediate_scale: torch.Tensor,
    routes: MXFP4SortedRoutes,
    package_w2: torch.Tensor,
    package_w2_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    b_layout: int,
    deferred_out: torch.Tensor | None,
    do_finalize: bool,
    force_reduce: bool,
    initialize_unowned_routes: bool,
    activation_format: str,
    logical_k: int,
    out_initialized: bool,
    weight_nt: bool | None = None,
    owner_half: int | None,
) -> torch.Tensor:
    """Run the down GEMM over sorted block-scaled rows.

    ``b_layout`` names the W2 bank layout (``B_LAYOUT_*``). ``out_initialized``
    says an atomic stage 2's ``out`` already holds its base rows, zeros or an
    ``out_addend``'s rows, which the atomic adds accumulate onto.
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (
        invoke_gluon_mxfp4_moe_stage2_1x2,
    )

    inter_div = 1 if activation_format == "e4m3" else 2
    # Keep the physical A/W/scale buffers; skip only whole padded BK128
    # tiles. Short intermediates still need the two-tile stage2 prologue.
    stage2_logical_k = max(256, triton.cdiv(logical_k, 128) * 128)
    # Both stages consume the same route blocking so the lower-padding choice
    # does not require a second sort or any metadata conversion.
    return invoke_gluon_mxfp4_moe_stage2_1x2(
        intermediate[:, : stage2_logical_k // inter_div],
        package_w2.view(torch.uint8),
        routes.sorted_ids,
        routes.sorted_expert_ids,
        routes.num_valid_ids,
        out,
        routes.top_k,
        do_finalize,
        initialize_unowned_routes=initialize_unowned_routes,
        deferred_out=deferred_out,
        w2_scale=package_w2_scale.view(torch.uint8),
        a2_scale=intermediate_scale,
        sorted_weights=routes.sorted_weights,
        b_preshuffled=True,
        b_layout=b_layout,
        block_m=routes.block_m,
        sort_block_m=routes.block_m,
        force_reduce=force_reduce,
        input_sorted=True,
        a_format=activation_format,
        out_initialized=out_initialized,
        weight_nt=weight_nt,
        owner_half=owner_half,
        wide_tile=_stage2_wide_tile(
            routes.wide_tiles,
            routes.block_m,
            int(package_w2.shape[1]),
            stage2_logical_k,
            activation_format,
            b_layout,
            reduces=not do_finalize or force_reduce,
        ),
    )


def _package_prefill_operands(
    w13_weight, w2_weight, w13_mx_scale, w2_mx_scale
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Package-prefill W13, W13 scale, W2 and W2 scale views, and their layout.

    A gdot128 bank carries zero-copy aliases attached at load
    (``attach_prefill_aliases``). An N16 bank's rank-6 cells are viewed here,
    also without copying (``.view`` refuses rather than copies): W13
    ``(E, 2I, D/2)``, W13 scales ``(E, 2I, D/32)``, W2 ``(E, D, I/2)`` and W2
    scales ``(E, D, groups)``, with the groups padded to whole 8-group panels.
    Returns None when the weights are neither.
    """
    n16_shape = _n16_situ_bank(w13_weight, w2_weight, w13_mx_scale, w2_mx_scale)
    if n16_shape is not None:
        experts, hidden, inter = n16_shape
        return (
            w13_weight.view(experts, 2 * inter, hidden // 2),
            w13_mx_scale.view(experts, 2 * inter, hidden // MXFP4_BLOCK),
            w2_weight.view(experts, hidden, inter // 2),
            w2_mx_scale.view(experts, hidden, -1),
            B_LAYOUT_N16.value,
        )
    w13_package = _package_prefill_weights(w13_weight, required=False)
    w2_package = _package_prefill_weights(w2_weight, required=False)
    if w13_package is None or w2_package is None:
        return None
    return (*w13_package, *w2_package, B_LAYOUT_GDOT128.value)


def _package_stage2_k(package_w2_scale: torch.Tensor) -> int:
    """Padded W2 K width: whole 8-group scale panels (512 for 384 columns).

    gdot128 pads its W2 rows to this width; N16 rows stop at the real K bytes,
    so the width comes from the scale panels, which both layouts pad alike.
    """
    return int(package_w2_scale.shape[2]) * MXFP4_BLOCK


def _package_prefill_weights(
    weight: torch.Tensor, *, required: bool
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the package-prefill weight and scale aliases attached at load time.

    Returns None when they are missing, or raises if ``required``.
    """
    package = getattr(weight, "gluon_package_prefill_weight", None)
    scale = getattr(weight, "gluon_package_prefill_scale", None)
    if isinstance(package, torch.Tensor) and isinstance(scale, torch.Tensor):
        return package, scale
    if required:
        raise ValueError("package prefill requires gdot128-preshuffled weights")
    return None


def gluon_mxfp4_sorted_gate_up_gfx950(
    x_quantized: tuple[torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    *,
    intermediate: torch.Tensor,
    intermediate_scale: torch.Tensor,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_beta: float,
) -> MXFP4SortedRoutes:
    """Write sorted E2M1 gate/up rows for an all-local expert range.

    Routes are sorted in a fixed order that depends only on ``topk_ids``, so
    ranks holding different intermediate column slices of the same experts
    produce row-aligned outputs that concatenate along K.

    Args:
        x_quantized: Token-order E2M1 rows ``[tokens, hidden / 2]`` and their
            CDNA4-swizzled E8M0 scales.
        topk_weights: FP32 route weights ``[tokens, top_k]``.
        topk_ids: Expert IDs ``[tokens, top_k]``; every expert is local.
        w13_weight: Processed gate/up weight with package-prefill aliases.
        intermediate: uint8 destination with at least
            ``sorted_route_capacity`` rows of ``I / 2`` bytes, where
            I is this weight's intermediate width.
        intermediate_scale: uint8 scale destination of at least the capacity
            rounded up to 32 rows by ``I / 32`` contiguous columns.
        swiglu_alpha, swiglu_limit, swiglu_beta: Activation parameters of the
            expert layer.

    Returns:
        The sorted route metadata for ``gluon_mxfp4_sorted_down_gfx950``.
    """
    package_w13, package_w13_scale = _package_prefill_weights(w13_weight, required=True)
    rows, hidden_dim, _, _ = _mxfp4_input_metadata(x_quantized)
    experts = int(package_w13.shape[0])
    inter_dim = int(package_w13.shape[1]) // 2
    top_k = int(topk_ids.shape[1])
    capacity = sorted_route_capacity(rows, experts, top_k)
    if rows < _PACKAGE_PREFILL_MIN_M:
        raise ValueError(
            f"sorted gate/up needs at least {_PACKAGE_PREFILL_MIN_M} tokens, got {rows}"
        )
    if inter_dim % 256:
        raise ValueError(
            f"sorted gate/up needs a whole number of 256-wide scale panels, got "
            f"intermediate width {inter_dim}"
        )
    if (
        intermediate.dtype != torch.uint8
        or intermediate.shape[0] < capacity
        or intermediate.shape[1] * 2 != inter_dim
        or intermediate_scale.dtype != torch.uint8
        or intermediate_scale.shape[0] < triton.cdiv(capacity, 32) * 32
        or intermediate_scale.shape[1] * MXFP4_BLOCK != inter_dim
        or not intermediate_scale.is_contiguous()
    ):
        raise ValueError(
            f"sorted gate/up needs uint8 [>= {capacity}, {inter_dim // 2}] rows and "
            f"contiguous [>= {triton.cdiv(capacity, 32) * 32}, "
            f"{inter_dim // MXFP4_BLOCK}] scales; got {tuple(intermediate.shape)} "
            f"and {tuple(intermediate_scale.shape)}"
        )
    config = _select_sorted_moe_config(
        rows,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_experts=experts,
        top_k=top_k,
        swiglu_args=(swiglu_alpha, swiglu_limit, swiglu_beta),
    )
    routes, _, _, _ = _package_prefill_gate_up(
        x_quantized,
        None,
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        package_w13,
        package_w13_scale,
        config,
        b_layout=B_LAYOUT_GDOT128.value,
        expert_start=0,
        out_dtype=torch.bfloat16,
        model_dim=hidden_dim,
        activation_format="e2m1",
        swiglu_args=(swiglu_alpha, swiglu_limit, swiglu_beta),
        situ_linear_beta=None,
        intermediate=intermediate,
        intermediate_scale=intermediate_scale,
        output_k=inter_dim,
        deterministic_order=True,
        local_route_map=None,
        out=None,
        fuse_scale=False,
        zero_out=False,
        owner_rows=None,
    )
    return routes


def gluon_mxfp4_sorted_down_gfx950(
    intermediate: torch.Tensor,
    intermediate_scale: torch.Tensor,
    routes: MXFP4SortedRoutes,
    w2_weight: torch.Tensor,
    *,
    deferred_out: torch.Tensor,
) -> torch.Tensor:
    """Project sorted E2M1 rows through a down weight into unweighted routes.

    Args:
        intermediate: Sorted uint8 rows covering the weight's full K, at least
            ``routes.sorted_ids`` rows; the row pitch may exceed K / 2 bytes.
        intermediate_scale: Contiguous CDNA4 scale panels for those rows,
            ``K / 32`` columns.
        routes: Metadata from ``gluon_mxfp4_sorted_gate_up_gfx950``.
        w2_weight: Processed down weight with package-prefill aliases; its
            output width N may be any column slice of the layer's output.
        deferred_out: Contiguous BF16 ``[tokens * top_k, N]`` destination in
            token/slot order.

    Returns:
        ``deferred_out`` holding every route's FP32-accumulated output,
        rounded once to BF16.
    """
    package_w2, package_w2_scale = _package_prefill_weights(w2_weight, required=True)
    width = int(package_w2.shape[1])
    k = int(package_w2.shape[2]) * 2
    if (
        intermediate.dtype != torch.uint8
        or intermediate.shape[0] < routes.sorted_ids.shape[0]
        or intermediate.shape[1] * 2 < k
        or intermediate.stride(1) != 1
        or intermediate_scale.shape[1] * MXFP4_BLOCK != k
        or deferred_out.shape != (routes.rows * routes.top_k, width)
        or deferred_out.dtype != torch.bfloat16
        or not deferred_out.is_contiguous()
    ):
        raise ValueError(
            f"sorted down with weight [*, {width}, {k // 2}] needs uint8 rows of "
            f">= {k // 2} bytes, {k // MXFP4_BLOCK} scale columns and a contiguous "
            f"BF16 [{routes.rows * routes.top_k}, {width}] destination; got "
            f"{tuple(intermediate.shape)}, {tuple(intermediate_scale.shape)} and "
            f"{tuple(deferred_out.shape)} {deferred_out.dtype}"
        )
    # Deferred stage 2 writes only deferred_out; this view carries the token count.
    out = deferred_out.view(routes.rows, routes.top_k * width)[:, :width]
    return _package_prefill_down(
        intermediate[:, : k // 2],
        intermediate_scale,
        routes,
        package_w2,
        package_w2_scale,
        out,
        b_layout=B_LAYOUT_GDOT128.value,
        deferred_out=deferred_out,
        do_finalize=False,
        force_reduce=False,
        initialize_unowned_routes=False,
        activation_format="e2m1",
        logical_k=k,
        out_initialized=False,
        owner_half=None,
    )


def gluon_mxfp_dynamic_mxfp4_fused_moe(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    top_k: int,
    correction_bias: torch.Tensor | None,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    routing_method_type: int = 0,
    w13_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_beta: float = 1.0,
    precomputed_topk_weights: torch.Tensor | None = None,
    precomputed_topk_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Route + dispatch + combine for dynamic MXFP4 activations on gfx950.

    The route path follows DeepSeek/Kimi grouped-biased top-k when the model
    supplies a correction bias; the small-M decode case fuses top-k and ragged
    metadata construction in one Gluon kernel.
    """
    route_dtype = router_logits.dtype

    has_precomputed_topk = (
        precomputed_topk_weights is not None and precomputed_topk_ids is not None
    )
    n_tokens = router_logits.shape[0]
    # Package prefill is selected automatically by batch size and weight layout
    # (see _maybe_gluon_package_mxfp4_prefill); it returns None when not
    # applicable and the dispatch falls through to decode / the reference path.
    # It uses the in-house gluon_moe_sorting and runs on the caller's stream, so
    # no cross-stream fence or default-stream ownership is required.
    package_prefill_out = _maybe_gluon_package_mxfp4_prefill(
        hidden_states,
        router_logits,
        w13_weight,
        w2_weight,
        prefer_wide=False,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        top_k=top_k,
        correction_bias=correction_bias,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        routing_method_type=routing_method_type,
        precomputed_topk_weights=precomputed_topk_weights,
        precomputed_topk_ids=precomputed_topk_ids,
        out_dtype=out_dtype,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
        do_finalize=True,
        x_quantized=None,
        expert_start=0,
        global_num_experts=None,
    )
    if package_prefill_out is not None:
        return package_prefill_out

    # Small-M decode fast paths (M < _PACKAGE_PREFILL_MIN_M). The kernel is
    # selected purely by batch size and whether the caller supplied precomputed
    # top-k; each helper returns None when the weights/shapes are unsupported
    # and the dispatch falls through to the generic reference path below.
    if has_precomputed_topk:
        if int(n_tokens) <= _DECODE_MAX_M:
            decode_out = _maybe_precomputed_mxfp4_direct_mfma_decode(
                hidden_states,
                w13_weight,
                w2_weight,
                w13_mx_scale=w13_mx_scale,
                w2_mx_scale=w2_mx_scale,
                top_k=top_k,
                w13_bias=w13_bias,
                w2_bias=w2_bias,
                out_dtype=out_dtype,
                max_m=_DECODE_MAX_M,
                route_tile_max_m=0,
                precomputed_topk_weights=precomputed_topk_weights,
                precomputed_topk_ids=precomputed_topk_ids,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                swiglu_beta=swiglu_beta,
                expert_start=0,
                global_num_experts=None,
                do_finalize=True,
                x_quantized=None,
            )
            if decode_out is not None:
                return decode_out

            if int(n_tokens) >= _PRECOMPUTED_MFMA_MIN_M:
                decode_out = _maybe_precomputed_mxfp4_mfma_decode(
                    hidden_states,
                    router_logits,
                    w13_weight,
                    w2_weight,
                    w13_mx_scale=w13_mx_scale,
                    w2_mx_scale=w2_mx_scale,
                    top_k=top_k,
                    w13_bias=w13_bias,
                    w2_bias=w2_bias,
                    out_dtype=out_dtype,
                    max_m=_DECODE_MAX_M,
                    precomputed_topk_weights=precomputed_topk_weights,
                    precomputed_topk_ids=precomputed_topk_ids,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_limit=swiglu_limit,
                    swiglu_beta=swiglu_beta,
                )
                if decode_out is not None:
                    return decode_out

    else:
        if int(n_tokens) <= _DECODE_MAX_M:
            decode_out = _maybe_route_owned_mxfp4_mfma_decode(
                hidden_states,
                router_logits,
                w13_weight,
                w2_weight,
                w13_mx_scale=w13_mx_scale,
                w2_mx_scale=w2_mx_scale,
                top_k=top_k,
                correction_bias=correction_bias,
                n_group=n_group,
                topk_group=topk_group,
                routed_scaling_factor=routed_scaling_factor,
                normalize_topk_weights=normalize_topk_weights,
                routing_method_type=routing_method_type,
                w13_bias=w13_bias,
                w2_bias=w2_bias,
                out_dtype=out_dtype,
                max_m=_DECODE_MAX_M,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                swiglu_beta=swiglu_beta,
                allow_generic_fallback=True,
            )
            if decode_out is not None:
                return decode_out

    if has_precomputed_topk:
        ragged_metadata, gather_indx, scatter_indx, gate_scal = _route_from_topk(
            precomputed_topk_weights.to(torch.float32),
            precomputed_topk_ids.to(torch.int32),
            num_experts=router_logits.shape[1],
            dtype=route_dtype,
        )
    else:
        ragged_metadata, gather_indx, scatter_indx, gate_scal = _dynamic_mxfp4_route(
            router_logits,
            top_k,
            correction_bias=correction_bias,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            normalize_topk_weights=normalize_topk_weights,
            routing_method_type=routing_method_type,
            dtype=route_dtype,
        )
    return _gluon_mxfp_dynamic_mxfp4_fused_moe_from_route(
        hidden_states,
        w13_weight,
        w2_weight,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        ragged_metadata=ragged_metadata,
        gather_indx=gather_indx,
        scatter_indx=scatter_indx,
        gate_scal=gate_scal,
        top_k=top_k,
        w13_bias=w13_bias,
        w2_bias=w2_bias,
        out_dtype=out_dtype,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
    )


def gluon_mxfp_precomputed_mxfp4_fused_moe(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    expert_start: int,
    global_num_experts: int,
    do_finalize: bool,
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    w13_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_beta: float = 1.0,
    out: torch.Tensor | None = None,
    deferred_out: torch.Tensor | None = None,
    out_addend: Callable[[torch.Tensor | None], torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor]:
    """Dispatch precomputed routes through dynamic A4W4 gfx950 experts.

    Expert IDs are global and local weights form the contiguous range starting
    at ``expert_start``. Only deferred rows selected by the returned local map
    are defined; consumers must not read routes marked ``-1``.
    Deferred mode returns one canonical row per route so
    the shared model epilogue can normalize, weight, and reduce across ranks.
    ``out`` is the finalized ``[tokens, hidden]`` destination; with
    ``do_finalize=False``, ``deferred_out`` may be a contiguous BF16
    ``[tokens * top_k, hidden]`` route destination that overlaps no input.
    ``out_addend`` produces rows added to the finalized output: the package
    path's atomic down GEMM calls ``out_addend(out)`` after the gate/up GEMM
    and adds onto the rows it leaves there; other paths add the tensor
    ``out_addend(None)`` returns to their output.
    """
    return _apply_precomputed_mxfp4(
        hidden_states,
        topk_weights,
        topk_ids,
        w13_weight,
        w2_weight,
        assume_concentrated_routes=False,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        expert_start=expert_start,
        global_num_experts=global_num_experts,
        do_finalize=do_finalize,
        x_quantized=x_quantized,
        w13_bias=w13_bias,
        w2_bias=w2_bias,
        out_dtype=out_dtype,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
        out=out,
        deferred_out=deferred_out,
        out_addend=out_addend,
    )


def _matches_ep4_package(weight: torch.Tensor, scale: torch.Tensor, n: int) -> bool:
    """Require both load-time aliases to describe the current route-tile operands."""
    aliases = _package_prefill_weights(weight, required=False)
    if aliases is None:
        return False
    packed, scales = aliases
    # Only inspect storage on materialized operands. Tensor subclasses may
    # model devices without real storage (e.g. FakeTensor).
    if any(
        type(t) not in (torch.Tensor, torch.nn.Parameter) or t.is_meta
        for t in (weight, scale, packed, scales)
    ):
        return False
    # Undo preprocess.attach_prefill_aliases with views. is_set_to checks
    # storage, offset, shape and strides without reading device data.
    return (
        _extract_gluon_raw_w(weight) is weight
        and weight.shape == (64, 2048, n)
        and weight.dtype == torch.uint8
        and getattr(weight, "is_shuffled_for_gluon_dot", False)
        and getattr(weight, "gluon_dot_block_k_pk", None) == 128
        and getattr(weight, "gluon_dot_block_n", None) == 128
        and getattr(weight, "original_k_pk", 2048) == 2048
        and getattr(weight, "original_n", n) == n
        and packed.shape == (64, n, 2048)
        and packed.dtype == getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        and packed.is_contiguous()
        and packed.view(torch.uint8).view_as(weight).is_set_to(weight)
        and scale.dtype == scales.dtype == torch.uint8
        and scales.shape == (64, n, 128)
        and scales.is_contiguous()
        and scales.data_ptr() % 4 == 0
        and scales.view(64, n // 32, 4096).mT.is_set_to(scale)
    )


def _has_ep4_gdot128_aliases(
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
) -> bool:
    """Warm the same schedule that the live weight and scale views select."""
    return _matches_ep4_package(w13_weight, w13_scale, 8192) and _matches_ep4_package(
        w2_weight, w2_scale, 4096
    )


def _apply_precomputed_mxfp4(
    hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    assume_concentrated_routes: bool,
    split: SplitRoutePlan | None = None,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    expert_start: int,
    global_num_experts: int,
    do_finalize: bool,
    x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    w13_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_beta: float,
    out: torch.Tensor | None,
    deferred_out: torch.Tensor | None,
    out_addend: Callable[[torch.Tensor | None], torch.Tensor] | None,
) -> torch.Tensor | tuple[torch.Tensor, None, torch.Tensor]:
    if do_finalize and deferred_out is not None:
        raise ValueError("deferred_out requires do_finalize=False")
    if out_addend is not None and not do_finalize:
        raise ValueError("out_addend requires do_finalize=True")
    if not do_finalize and out is not None:
        raise ValueError("deferred routes take deferred_out, not out")
    rows, hidden_dim, device, input_dtype = _mxfp4_input_metadata(hidden_states)
    if isinstance(hidden_states, tuple):
        _resolve_mxfp4_activation(hidden_states, x_quantized)
    if topk_ids.ndim != 2:
        raise ValueError(f"topk_ids must be rank-2, got {tuple(topk_ids.shape)}")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "topk_weights and topk_ids must have the same shape, got "
            f"{tuple(topk_weights.shape)} and {tuple(topk_ids.shape)}"
        )

    w13_raw = _extract_gluon_raw_w_unshuffled(w13_weight)
    if not isinstance(w13_raw, torch.Tensor) or w13_raw.ndim != 3:
        raise ValueError("w13_weight must expose a rank-3 expert weight tensor")
    num_experts = int(w13_raw.shape[0])
    if (
        expert_start < 0
        or global_num_experts < num_experts
        or expert_start + num_experts > global_num_experts
    ):
        raise ValueError("local expert range exceeds global expert count")
    n_tokens, top_k = topk_ids.shape
    if n_tokens != rows:
        raise ValueError("input and top-k must have the same token count")
    if deferred_out is not None:
        if out_dtype != torch.bfloat16:
            raise ValueError("deferred output requires BF16 output dtype")
        _validate_deferred_out(
            deferred_out,
            tokens=n_tokens,
            topk=top_k,
            width=hidden_dim,
            device=device,
            inputs=(
                *(
                    hidden_states
                    if isinstance(hidden_states, tuple)
                    else (hidden_states,)
                ),
                *(x_quantized if x_quantized is not None else ()),
                topk_weights,
                topk_ids,
                w13_raw,
                _extract_gluon_raw_w(w13_weight),
                _extract_gluon_raw_w_unshuffled(w2_weight),
                _extract_gluon_raw_w(w2_weight),
                _extract_gluon_raw_s(w13_mx_scale),
                _extract_gluon_raw_s(w2_mx_scale),
                w13_bias,
                w2_bias,
            ),
        )
    if n_tokens == 0:
        destination = out if do_finalize else deferred_out
        empty = (
            destination
            if destination is not None
            else torch.empty((0, hidden_dim), dtype=out_dtype, device=device)
        )
        if do_finalize:
            return empty
        return (
            empty,
            None,
            torch.empty((0,), dtype=torch.int32, device=device),
        )

    if split is not None and not (
        not do_finalize
        and (n_tokens, hidden_dim, num_experts, global_num_experts, top_k)
        == (split.rows, 4096, 64, 256, 8)
        and expert_start == split.rank * 64
        and isinstance(hidden_states, tuple)
        and input_dtype == out_dtype == torch.bfloat16
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
        and (swiglu_alpha, swiglu_limit, swiglu_beta) == (1.0, 0.0, 0.0)
        and hidden_states[1].shape == (4096, n_tokens // 32)
        and hidden_states[1].stride() == (1, 4096)
        and hidden_states[1].data_ptr() % 4 == 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        split = None
    shape = (hidden_dim, w13_raw.shape[2] // 2, num_experts, global_num_experts, top_k)
    packed_input = hidden_states if isinstance(hidden_states, tuple) else x_quantized
    prefer_wide = (
        assume_concentrated_routes
        and not do_finalize
        and packed_input is not None
        and topk_ids.is_contiguous()
        and input_dtype == out_dtype == torch.bfloat16
        and w13_bias is None
        and w2_bias is None
        and (swiglu_alpha, swiglu_limit, swiglu_beta) == (1.0, 0.0, 0.0)
        and n_tokens in _CONCENTRATED_WIDE_ROWS.get(shape, ())
        and can_gather_scale_words(packed_input[1])
        and _has_ep4_gdot128_aliases(w13_weight, w13_mx_scale, w2_weight, w2_mx_scale)
    )
    direct_max_m = _DECODE_MAX_M if do_finalize else _DEFERRED_DIRECT_DECODE_MAX_M
    direct_out = _maybe_precomputed_mxfp4_direct_mfma_decode(
        hidden_states,
        w13_weight,
        w2_weight,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        top_k=int(top_k),
        w13_bias=w13_bias,
        w2_bias=w2_bias,
        out_dtype=out_dtype,
        max_m=direct_max_m,
        route_tile_max_m=0 if do_finalize or prefer_wide else _ROUTE_TILE_MAX_M,
        precomputed_topk_weights=topk_weights,
        precomputed_topk_ids=topk_ids,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
        expert_start=expert_start,
        global_num_experts=global_num_experts,
        do_finalize=do_finalize,
        x_quantized=x_quantized,
        out=out if do_finalize else deferred_out,
    )
    if direct_out is not None:
        if out_addend is not None:
            direct_out.add_(out_addend(None))
        return direct_out

    package_out = _maybe_gluon_package_mxfp4_prefill(
        hidden_states,
        topk_weights,
        w13_weight,
        w2_weight,
        prefer_wide=prefer_wide,
        split=split,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        top_k=int(top_k),
        correction_bias=None,
        n_group=0,
        topk_group=0,
        routed_scaling_factor=1.0,
        normalize_topk_weights=False,
        routing_method_type=0,
        precomputed_topk_weights=topk_weights,
        precomputed_topk_ids=topk_ids,
        out_dtype=out_dtype,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
        do_finalize=do_finalize,
        x_quantized=x_quantized,
        expert_start=expert_start,
        global_num_experts=global_num_experts,
        out=out,
        deferred_out=deferred_out,
        out_addend=out_addend,
    )
    if package_out is not None:
        return package_out
    if (
        isinstance(hidden_states, tuple)
        or expert_start != 0
        or global_num_experts != num_experts
        or not do_finalize
    ):
        raise ValueError(
            "gfx950 dynamic A4W4 EP requires the direct decode or package prefill path"
        )
    ragged_metadata, gather_indx, scatter_indx, gate_scal = _route_from_topk(
        topk_weights,
        topk_ids,
        num_experts,
        dtype=topk_weights.dtype,
    )

    routed = _gluon_mxfp_dynamic_mxfp4_fused_moe_from_route(
        hidden_states,
        w13_weight,
        w2_weight,
        w13_mx_scale=w13_mx_scale,
        w2_mx_scale=w2_mx_scale,
        ragged_metadata=ragged_metadata,
        gather_indx=gather_indx,
        scatter_indx=scatter_indx,
        gate_scal=gate_scal,
        top_k=int(topk_ids.shape[1]),
        w13_bias=w13_bias,
        w2_bias=w2_bias,
        out_dtype=out_dtype,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_beta=swiglu_beta,
        out=out,
    )
    if out_addend is not None:
        routed.add_(out_addend(None))
    return routed


def _gluon_mxfp_dynamic_mxfp4_fused_moe_from_route(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    *,
    w13_mx_scale: torch.Tensor,
    w2_mx_scale: torch.Tensor,
    ragged_metadata: RaggedTensorMetadata,
    gather_indx: torch.Tensor,
    scatter_indx: torch.Tensor,
    gate_scal: torch.Tensor,
    top_k: int,
    w13_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_beta: float = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    n_tokens = hidden_states.shape[0]

    act = FusedActivation(
        FnSpecs("swiglu"),
        (swiglu_alpha, swiglu_limit, swiglu_beta),
    )

    gemm1_input, gemm1_scale = _quantize_mxfp4_activation(
        hidden_states,
        gather_indx=gather_indx,
        ragged_metadata=ragged_metadata,
    )
    intermediate_cache, gemm2_scale = gluon_mxfp_ragged_matmul(
        gemm1_input,
        w13_weight,
        w13_bias,
        w_mx_scale=w13_mx_scale,
        x_mx_scale=gemm1_scale,
        x_format="e2m1",
        out_dtype=out_dtype,
        a_ragged_metadata=ragged_metadata,
        fused_activation=act,
        out_quant_format="mxfp4",
        x_scale_ragged_padded=True,
    )
    return gluon_mxfp_ragged_matmul(
        intermediate_cache,
        w2_weight,
        w2_bias,
        w_mx_scale=w2_mx_scale,
        x_mx_scale=gemm2_scale,
        x_format="e2m1",
        out_dtype=out_dtype,
        a_ragged_metadata=ragged_metadata,
        scatter_indx=scatter_indx,
        gammas=gate_scal,
        n_tokens=n_tokens,
        n_expts_act=top_k,
        x_scale_ragged_padded=True,
        out=out,
    )


def _dynamic_mxfp4_route(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    correction_bias: torch.Tensor | None,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    routing_method_type: int,
    dtype: torch.dtype,
) -> tuple[RaggedTensorMetadata, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens = router_logits.shape[0]

    if int(routing_method_type) == _ROUTING_METHOD_RENORMALIZE:
        return default_packed_topk_route(
            router_logits,
            top_k,
            normalize_topk_weights=normalize_topk_weights,
            dtype=dtype,
        )

    if _uses_grouped_routing(n_group, topk_group):
        if correction_bias is None:
            return default_grouped_route(
                router_logits,
                top_k,
                n_group=n_group,
                topk_group=topk_group,
                routed_scaling_factor=routed_scaling_factor,
                normalize_topk_weights=normalize_topk_weights,
                dtype=dtype,
            )
        if n_tokens <= SMALLM_MAX_M and gluon_biased_grouped_route_supported(
            router_logits,
            correction_bias,
            top_k,
            n_group=n_group,
            topk_group=topk_group,
            dtype=dtype,
        ):
            return gluon_biased_grouped_fused_route(
                router_logits,
                correction_bias,
                top_k,
                n_group=n_group,
                topk_group=topk_group,
                routed_scaling_factor=routed_scaling_factor,
                normalize_topk_weights=normalize_topk_weights,
                dtype=dtype,
            )
        return default_biased_grouped_route(
            router_logits,
            correction_bias,
            top_k,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            normalize_topk_weights=normalize_topk_weights,
            dtype=dtype,
        )

    if _has_incomplete_grouped_routing(n_group, topk_group):
        raise ValueError(
            "grouped routing requires both n_group and topk_group; "
            f"got n_group={n_group}, topk_group={topk_group}"
        )

    if correction_bias is not None:
        return default_biased_route(
            router_logits,
            correction_bias,
            top_k,
            routed_scaling_factor=routed_scaling_factor,
            normalize_topk_weights=normalize_topk_weights,
            dtype=dtype,
        )

    # Dynamic MXFP4 follows runtime TopK semantics: select from the full-row
    # softmax. With normalize_topk_weights=False, gate weights must remain
    # full-row probabilities instead of selected-logit softmax probabilities.
    return default_scaled_route(
        router_logits,
        top_k,
        routed_scaling_factor=routed_scaling_factor,
        normalize_topk_weights=normalize_topk_weights,
        dtype=dtype,
    )
