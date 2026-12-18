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

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# ===-----------------------------------------------------------------------===#
# NVFP4 MegaMoE: TRT-LLM (NVIDIA SM100)
# ===-----------------------------------------------------------------------===#


def trtllm_mega_moe_process_weights(plan: dict, w: torch.nn.Module) -> None:
    from tokenspeed_kernel.thirdparty.cute_dsl.mega_moe.blocked_scale import to_blocked

    del plan
    if w.tp_size != 1:
        raise ValueError("NVFP4 MegaMoE requires MoE TP=1")
    gate_scale, up_scale = w.w13_weight_scale_2.unbind(dim=1)
    if not torch.equal(gate_scale, up_scale):
        raise ValueError("NVFP4 MegaMoE requires equal gate/up weight_scale_2")
    experts = w.num_local_experts
    intermediate = w.intermediate_size
    for name in ("w13_weight", "w13_weight_scale"):
        tensor = getattr(w, name).data.view(torch.uint8)
        gate, up = tensor.split(intermediate, dim=1)
        packed = torch.stack(
            (
                gate.reshape(experts, intermediate // 16, 16, -1),
                up.reshape(experts, intermediate // 16, 16, -1),
            ),
            dim=2,
        )
        getattr(w, name).data = packed.reshape_as(tensor).contiguous()
    for name in ("w13_weight_scale", "w2_weight_scale"):
        tensor = getattr(w, name).data.view(torch.float8_e4m3fn)
        getattr(w, name).data = torch.stack(
            [to_blocked(sf).view(torch.uint8) for sf in tensor]
        )
    w.w13_input_scale_quant = torch.nn.Parameter(
        w.w13_input_scale.reciprocal(), requires_grad=False
    )
    w.mega_fc1_alpha = torch.nn.Parameter(
        (w.w13_input_scale * gate_scale).float(), requires_grad=False
    )
    w.mega_fc2_alpha = torch.nn.Parameter(
        (w.w2_input_scale * w.w2_weight_scale_2).float(), requires_grad=False
    )
    w.mega_fc1_norm = torch.nn.Parameter(
        w.w2_input_scale.reciprocal().expand(experts).contiguous(), requires_grad=False
    )
    for name in (
        "w13_input_scale",
        "w2_input_scale",
        "w13_weight_scale_2",
        "w2_weight_scale_2",
    ):
        delattr(w, name)


@register_kernel(
    "moe",
    "apply",
    name="trtllm_nvfp4_mega_moe_apply",
    solution="mega_moe",
    weight_preprocessor=trtllm_mega_moe_process_weights,
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 3),
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.uint8}),
    traits={
        "weight_dtype": frozenset({"nvfp4"}),
        "activation": frozenset({"silu", "situ"}),
        "routing_mode": frozenset({"precomputed_topk"}),
        "topk_weights_dtype": frozenset({torch.float32}),
        "supports_deferred_finalize": frozenset({False}),
        "supports_ep": frozenset({True}),
        "supports_all_to_all_ep": frozenset({False}),
        "ispp_alignment": frozenset({16}),
        "internal_activation_dtype": frozenset({"input"}),
        "supports_bias": frozenset({False}),
    },
    priority=Priority.PORTABLE - 1,
)
def trtllm_nvfp4_mega_moe_apply(
    plan: dict,
    x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    w: torch.nn.Module,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_tokens_global: int,
    max_num_tokens_per_gpu: int,
    do_finalize: bool,
    enable_pdl: bool,
    routing_prepared: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Dispatch NVFP4 tokens, run gated SiLU or SiTU experts, and combine on the source ranks.

    Uses the upstream heuristic by default. Set MEGAMOE_TACTIC_AUTOTUNE=1
    identically on every EP rank before startup to participate in FlashInfer's
    autotuning context and reuse tuned tactics across compatible layers.
    Autotuning includes input staging in each measured call. One buffer set
    sized by the configured autotuning maximum backs all token views and tactics.
    Fixed scratch offsets let captured calls alternate sizes without host resets.
    Outside tuning, cache misses use the heuristic tactic. Tune and warm up
    before CUDA graph capture; all EP ranks must enter with identical caches.

    Args:
        plan: Selected NVFP4 MoE plan containing the EP process group.
        x: BF16 activations, or packed E2M1 activations and linear E4M3 scales.
        w: Local expert module with MegaMoE-prepared weights.
        router_logits: Unused; routes are supplied explicitly.
        topk_weights: Final routing weights, including the model routing scale.
        topk_ids: Global expert indices for local tokens.
        num_tokens_global: Global token capacity for this collective step.
        max_num_tokens_per_gpu: Rank-identical local token bound for this call.
        do_finalize: Must be true; this operation owns the complete routed result.
        enable_pdl: Reserved; the vendored kernel controls its own launch ordering.
        routing_prepared: Packed activations and scales in the workspace whose
            routes have already been staged and padded.

    Returns:
        Local BF16 routed output, valid until the next use of the shared workspace.
    """
    from tokenspeed_kernel.thirdparty.cute_dsl.mega_moe.runner import get_runner

    del router_logits, num_tokens_global, enable_pdl
    if not do_finalize:
        raise ValueError("MegaMoE requires complete finalization")
    if routing_prepared is not None:
        x = routing_prepared
    prequantized = isinstance(x, tuple)
    if not prequantized and x.dtype != torch.bfloat16:
        raise ValueError("MegaMoE requires BF16 or prequantized NVFP4 inputs")
    runner = get_runner(plan, w, prequantized=prequantized)
    weights = (
        w.w13_weight,
        w.w13_weight_scale,
        w.w2_weight,
        w.w2_weight_scale,
        w.mega_fc1_alpha,
        w.mega_fc2_alpha,
        w.mega_fc1_norm,
    )
    routed_input = x if prequantized else (x, w.w13_input_scale_quant)
    return runner.run(
        routed_input,
        topk_ids,
        topk_weights,
        weights,
        max_num_tokens_per_gpu,
        inputs_staged=routing_prepared is not None,
    )


def _prepare_mega_moe_inputs(plan, w, x, topk_ids, topk_weights, max_tokens):
    from tokenspeed_kernel.thirdparty.cute_dsl.mega_moe.runner import get_runner

    runner = get_runner(plan, w, prequantized=True)
    return runner.prepare_inputs(
        x, w.w13_input_scale_quant, topk_ids, topk_weights, max_tokens
    )


def _prepare_mega_moe_input_buffers(plan: dict, w: torch.nn.Module):
    from tokenspeed_kernel.thirdparty.cute_dsl.mega_moe.runner import get_runner

    runner = get_runner(plan, w, prequantized=True)
    runner._ensure_workspace()
    return runner.input_buffers


trtllm_nvfp4_mega_moe_apply._tokenspeed_prepare_input_buffers = (  # type: ignore[attr-defined]
    _prepare_mega_moe_input_buffers
)
trtllm_nvfp4_mega_moe_apply._tokenspeed_prepare_mega_moe_inputs = (  # type: ignore[attr-defined]
    _prepare_mega_moe_inputs
)


@register_kernel(
    "moe",
    "mxfp4_down",
    name="cute_dsl_mxfp4_down",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
    ),
    signatures=format_signatures("x", "dense", {torch.float8_e4m3fn}),
    traits={
        # The trtllm-gen route tiles of up to 64 rows, whose FC1 writes R8c4 scales.
        "route_tile": frozenset({8, 16, 32, 64}),
        "block_scale_layout": frozenset({"8x4"}),
        # One CTA accumulates all of K in order, as the native FC2 must for bit identity.
        "mma_k": frozenset({32, 64}),
        "k_slices": frozenset({1}),
        # 128-row hidden tiles and 128-wide K stages.
        "hidden_alignment": frozenset({128}),
        "ispp_alignment": frozenset({128}),
    },
    priority=Priority.SPECIALIZED,
)
def cute_dsl_mxfp4_down(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    num_tiles: torch.Tensor,
    out: torch.Tensor,
    *,
    tile_n: int,
    mma_k: int,
    enable_pdl: bool,
) -> None:
    """Persistent MXFP8 x MXFP4 down projection on trtllm-gen route tiles.

    Args:
        x: [rows, k] MXFP8 FC1 output in permuted route order; k is a
            multiple of 128.
        x_scale: Its R8c4 E8M0 group-32 scales.
        w: [experts, hidden, k / 2] shuffled E2M1 down weights; hidden is a
            multiple of 128.
        w_scale: Their R128c4 E8M0 scales.
        tile_expert: torch.int32 local expert of each route tile.
        tile_limit: torch.int32 exclusive row limit of each route tile.
        num_tiles: torch.int32 [1] count of route tiles.
        out: BF16 FC2 rows in permuted route order, with hidden columns and at
            least the routing slot's padded row capacity. Only the rows covered
            by the route tiles are written; their values are bitwise identical
            to the trtllm-gen FC2 output.
        tile_n: Rows per route tile: a multiple of 8 in [8, 128], of which this
            registration serves 8, 16, 32 and 64.
        mma_k: K of each block-scaled MMA the trtllm-gen FC2 issues (32 or 64).
        enable_pdl: Launch as a programmatic dependent of the FC1 kernel.
    """
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_down import mxfp4_down

    mxfp4_down(
        x,
        x_scale,
        w,
        w_scale,
        tile_expert,
        tile_limit,
        num_tiles,
        out,
        tile_n=tile_n,
        mma_k=mma_k,
        enable_pdl=enable_pdl,
    )
