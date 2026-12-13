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

"""FP4 expert GEMMs using routes and quantized inputs produced in one launch."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Protocol

import torch
from flashinfer.autotuner import AutoTuner
from flashinfer.fused_moe import core
from flashinfer.fused_moe.da_moe import DABody
from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
from flashinfer.tllm_enums import RoutingInputMode, RoutingMethodType
from tokenspeed_kernel.thirdparty.cute_dsl.fused_nvfp4_routing import (
    MAX_ROUTING_ROWS,
    fused_nvfp4_routing,
)
from tokenspeed_kernel.thirdparty.flashinfer import uses_default_nvfp4_recipe
from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
    allocate_routing_slot,
    private_fp4_moe_module,
)

# Only host shape/dtype descriptors survive a call. A graph owns the actual storage.
_workspace_layouts: dict[tuple, tuple[tuple[torch.Size, torch.dtype], ...]] = {}


def supports_fused_routing(
    x: torch.Tensor,
    w: torch.nn.Module,
    logits: torch.Tensor,
) -> bool:
    """Full-card BF16 top-10 routing in the supported decode row range."""
    spec = w._spec
    return (
        x.ndim == 2
        and 128 <= x.shape[0] <= MAX_ROUTING_ROWS
        and x.shape[1] == 2560
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (10, 7)
        and logits.shape == (x.shape[0], 512)
        and x.device == logits.device == w.w13_input_scale_quant.device
        and x.dtype == logits.dtype == torch.bfloat16
        and w._routing_logits_dtype == torch.bfloat16
        and x.is_contiguous()
        and logits.is_contiguous()
        and x.data_ptr() % 16 == logits.data_ptr() % 16 == 0
        and spec.num_experts == spec.num_local_experts == 512
        and spec.top_k == 10
        and spec.ep_rank == 0
        and w.intermediate_size_per_partition == 640
        and w.gemm2_weights_fp4_shuffled.shape[1] == x.shape[1]
        and w._routing_method_type == RoutingMethodType.RenormalizeNaive
        and w._normalize_topk_weights
        and w._correction_bias is None
        and not w._n_group
        and not w._topk_group
        and w._routed_scaling_factor == 1.0
        and w.w13_input_scale_quant.dtype == torch.float32
        and w.w13_input_scale_quant.numel() == 1
        and uses_default_nvfp4_recipe()
    )


class _ExpertSpec(Protocol):
    """Minimal expert partition metadata required to build an NVFP4 MoE runner."""

    num_experts: int
    top_k: int


def make_nvfp4_runner(
    module: Any,
    spec: _ExpertSpec,
    local_experts: int,
    packed: torch.Tensor,
    scales: torch.Tensor,
    w: torch.nn.Module,
    body_kwargs: Mapping[str, Any],
) -> Any:
    """Build a TRT-LLM shuffled-weight NVFP4 ``MoERunner`` for one expert slice.

    Args:
        module: Loaded private FlashInfer SM100 FP4 MoE namespace returned by
            ``private_fp4_moe_module()``, exposing ``moe_op`` and ``MoERunner``.
        spec: Layer expert specification providing global ``num_experts`` and
            ``top_k``.
        local_experts: Number of experts executed by this runner (all local
            experts for single-domain execution, or half per locality domain).
        packed: Packed uint8 NVFP4 activation codes of shape
            ``[rows, hidden // 2]`` used to derive ``hidden_size`` and
            activation dtype.
        scales: E4M3 activation block scales of shape ``[rows, hidden // 16]``
            paired with ``packed``.
        w: Expert module supplying ``intermediate_size_per_partition``.
        body_kwargs: FlashInfer runner options from ``_nvfp4_runner_kwargs``;
            must contain ``gemm1_weights``, ``gemm1_weights_scale``, and
            ``activation_type``.

    Returns:
        A configured ``module.MoERunner`` instance bound to ``module.moe_op``
        for shuffled MajorK NVFP4 weights with ``local_experts`` local experts.
    """
    return module.MoERunner(
        module.moe_op,
        top_k=spec.top_k,
        num_local_experts=local_experts,
        dtype_act=core.deduce_trtllm_gen_tensor_dtype(packed, scales),
        dtype_weights=core.deduce_trtllm_gen_tensor_dtype(
            body_kwargs["gemm1_weights"], body_kwargs["gemm1_weights_scale"]
        ),
        fp8_quantization_type=core.Fp8QuantizationType.NoneFp8,
        hidden_size=packed.shape[1] * 2,
        intermediate_size=w.intermediate_size_per_partition,
        activation_type=body_kwargs["activation_type"],
        weight_layout=core.WeightLayout.MajorK,
        use_shuffled_weight=True,
        num_experts=spec.num_experts,
        num_fused_shared_experts=0,
    )


def try_fused_routing(
    x: torch.Tensor,
    w: torch.nn.Module,
    logits: torch.Tensor,
    body_kwargs: dict[str, Any],
    *,
    tune_max_num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run the fused frontend with a cached FlashInfer FromLogits tactic.

    Args:
        x: BF16 hidden states with one row per token.
        w: Processed NVFP4 expert weights and routing configuration.
        logits: BF16 routing scores with one column per expert.
        body_kwargs: Full FlashInfer body arguments from _nvfp4_runner_kwargs
            with the layer's routing parameters. The tactic and workspace
            lookup use gemm1_weights, gemm1_weights_scale, activation_type
            and enable_pdl.
        tune_max_num_tokens: Token ceiling for the FromLogits tuning buckets.

    Returns:
        FC2 output rows, top-k routing weights and the expanded-to-permuted
        row map for deferred finalization. Returns None for an unusable or
        missing tactic, or a missing workspace layout during graph capture.
    """
    rows, hidden = x.shape
    spec = w._spec
    device = x.device
    packed = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
    ids = torch.empty((rows, spec.top_k), dtype=torch.int32, device=device)
    weights = logits.new_empty((rows, spec.top_k))
    inputs = MoeRunnerInputs(
        output=core._alloc_trtllm_moe_output(rows, hidden, False, device),
        routing_logits=logits,
        topk_ids=ids,
        expert_weights=weights,
        hidden_states=packed,
        hidden_states_scale=scales,
        gemm1_lora_delta=None,
        per_token_scale=None,
    )
    module = private_fp4_moe_module()
    runner = make_nvfp4_runner(
        module, spec, spec.num_local_experts, packed, scales, w, body_kwargs
    )
    tuning = runner._make_tuning_config(
        inputs,
        routing_input_mode=RoutingInputMode.FromLogits,
        tune_max_num_tokens=tune_max_num_tokens,
        use_cuda_graph=True,
        use_cold_l2_cache=True,
    )
    _, tactic = AutoTuner.get().choose_one(
        "flashinfer::trtllm_fp4_block_scale_moe", [runner], tuning, inputs.to_list()
    )
    if tactic == -1:
        return None
    tile, config = map(int, tactic)
    if not 1 <= tile <= 256 or config < 0:
        return None
    # supports_fused_routing fixes the remaining model dimensions and dtypes.
    key = (device, rows, tile, config, body_kwargs["enable_pdl"])
    layout = _workspace_layouts.get(key)
    if layout is None and torch.cuda.is_current_stream_capturing():
        return None

    routing = allocate_routing_slot(
        ids, weights, num_experts=spec.num_experts, tile_n=tile
    )
    body = DABody(tactic=config, tile_n=tile)
    body_runner = module.DABodyRunner(runner)
    body_inputs = replace(inputs, routing_logits=None).to_list()
    fused_nvfp4_routing(
        logits,
        x,
        w.w13_input_scale_quant,
        packed=packed,
        scales=scales.view(torch.uint8),
        ids=ids,
        weights=weights,
        routing=routing,
        enable_pdl=body_kwargs["enable_pdl"],
    )
    if layout is None:
        workspace = tuple(
            t if isinstance(t, torch.Tensor) else torch.from_dlpack(t)
            for t in body_runner.prepare_body(body_inputs, body, routing, **body_kwargs)
        )
        if (
            len(workspace) != 7
            or workspace[4].shape[-1] != hidden
            or workspace[4].dtype != x.dtype
        ):
            raise RuntimeError("Unexpected FlashInfer NVFP4 body workspace layout")
        _workspace_layouts[key] = tuple((t.shape, t.dtype) for t in workspace)
    else:
        workspace = tuple(
            torch.empty(shape, dtype=dtype, device=device) for shape, dtype in layout
        )
    body_runner.forward_from_metadata(
        body_inputs, body, routing, workspace, **body_kwargs
    )
    return workspace[4], weights, routing.expanded_idx_to_permuted_idx
