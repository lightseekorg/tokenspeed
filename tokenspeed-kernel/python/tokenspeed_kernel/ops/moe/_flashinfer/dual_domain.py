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

"""Run two local expert ranges on the matching locality-domain streams."""

from collections.abc import Mapping
from typing import Any

import torch
from flashinfer.fused_moe.da_moe import DABody
from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
from flashinfer.locality_domain import get_localized_domains
from tokenspeed_kernel.ops.moe._flashinfer.fused_nvfp4 import make_nvfp4_runner
from tokenspeed_kernel.thirdparty.cute_dsl.fused_nvfp4_routing import (
    fused_nvfp4_dual_domain_routing,
)
from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
    allocate_dual_domain_routing,
    private_fp4_moe_module,
)


def _default_tile(runner, rows):
    return int(
        runner.moe_op.trtllm_fp4_moe_default_tile_n(
            int(runner.dtype_act),
            int(runner.dtype_weights),
            rows,
            runner.top_k,
            runner.hidden_size,
            runner.hidden_size_output,
            runner.intermediate_size,
            runner.num_local_experts,
            int(runner.activation_type),
            runner.use_per_token_scaling,
        )
    )


def _local_kwargs(kwargs, domain, experts):
    count = experts // 2
    local = dict(kwargs, local_expert_offset=domain * count)
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor) and value.numel() != 1:
            if value.shape[0] != experts:
                raise ValueError(
                    f"Unexpected expert dimension for {key}: {value.shape}"
                )
            local[key] = value.narrow(0, domain * count, count)
    return local


# Store only host layout descriptors; graph and eager calls own their scratch.
_layouts = {}


def dual_domain_apply(
    x: torch.Tensor,
    w: torch.nn.Module,
    logits: torch.Tensor,
    kwargs: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route BF16 rows from logits and run the two halves of localized NVFP4 weights.

    Warm each ``(device, rows, enable_pdl)`` geometry eagerly before CUDA graph
    capture so the host-only workspace layout descriptor is cached. Each call
    owns its scratch buffers, and both locality-domain streams rejoin the
    caller's stream before returning.

    Args:
        x: Contiguous CUDA BF16 hidden states of shape ``[rows, hidden]`` with
            ``33 <= rows <= 512`` and ``hidden == 2560``.
        w: Expert module on the same CUDA device providing ``_spec``
            (``num_experts == 512``, ``top_k == 10``),
            ``intermediate_size_per_partition == 640``, scalar FP32
            ``w13_input_scale_quant``, and shuffled NVFP4 expert weights
            whose two halves reside on locality domains 0 and 1.
        logits: Contiguous BF16 router scores of shape ``[rows, num_experts]``
            on the same CUDA device as ``x``.
        kwargs: FlashInfer NVFP4 runner options and full-expert weight/scale
            tensors from ``_nvfp4_runner_kwargs``. Must include ``enable_pdl``,
            ``activation_type``, ``gemm1_weights``, and ``gemm1_weights_scale``;
            every non-scalar tensor must have ``shape[0] == num_experts`` and is
            narrowed per domain.

    Returns:
        A 3-tuple ``(fc2_output, topk_weights, expanded_idx_to_permuted_idx)``
        for deferred finalization: concatenated per-domain BF16 FC2 rows of
        shape ``[2 * half_rows, hidden]``, BF16 top-k routing weights of shape
        ``[rows, top_k]``, and the flat int32 map of shape ``[rows * top_k]``
        from expanded ``(token, slot)`` indices into ``fc2_output``.
    """
    rows, hidden = x.shape
    experts = w._spec.num_experts
    ids = torch.empty((rows, w._spec.top_k), device=x.device, dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=logits.dtype)
    packed = x.new_empty((rows, hidden // 2), dtype=torch.uint8)
    scales = x.new_empty((rows, hidden // 16), dtype=torch.float8_e4m3fn)
    inputs = MoeRunnerInputs(
        output=torch.empty_like(x),
        routing_logits=None,
        topk_ids=ids,
        expert_weights=weights,
        hidden_states=packed,
        hidden_states_scale=scales,
        gemm1_lora_delta=None,
        per_token_scale=None,
    ).to_list()
    module = private_fp4_moe_module()
    runner = make_nvfp4_runner(module, w._spec, experts // 2, packed, scales, w, kwargs)
    # Geometry and recipe are fixed by the provider. The default tile is chosen
    # by the local runner, whose expert count differs from the full-card runner.
    key = (x.device, rows, kwargs["enable_pdl"])
    if key not in _layouts:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Warm the dual-domain expert bodies before graph capture"
            )
        tile = _default_tile(runner, rows)
    else:
        tile, _ = _layouts[key]
    body = DABody(tactic=-1, tile_n=tile)
    body_runner = module.DABodyRunner(runner)
    routing, slots = allocate_dual_domain_routing(
        ids, weights, num_experts=experts, tile_n=tile
    )
    options = [_local_kwargs(kwargs, i, experts) for i in range(2)]
    if key not in _layouts:
        buffers = body_runner.prepare_body(inputs, body, slots[0], **options[0])
        tensors = [
            t if isinstance(t, torch.Tensor) else torch.from_dlpack(t) for t in buffers
        ]
        if (
            len(tensors) != 7
            or tensors[4].dtype != x.dtype
            or tensors[4].shape[1] != hidden
        ):
            raise RuntimeError("Unexpected FlashInfer per-domain FC2 workspace")
        _layouts[key] = tile, tuple((t.shape, t.dtype) for t in tensors)
    _, layout = _layouts[key]
    half_rows = layout[4][0][0]
    output = x.new_empty((2 * half_rows, hidden))
    workspaces = [
        tuple(
            (
                output.narrow(0, i * half_rows, half_rows)
                if idx == 4
                else x.new_empty(shape, dtype=dtype)
            )
            for idx, (shape, dtype) in enumerate(layout)
        )
        for i in range(2)
    ]
    fused_nvfp4_dual_domain_routing(
        logits,
        x,
        w.w13_input_scale_quant,
        packed=packed,
        scales=scales.view(torch.uint8),
        ids=ids,
        weights=weights,
        storage=routing,
        second_output_row=half_rows,
        enable_pdl=kwargs["enable_pdl"],
    )
    streams = get_localized_domains(x.device).streams
    caller = torch.cuda.current_stream(x.device)
    for stream in streams:
        stream.wait_stream(caller)
    # FlashInfer 0.7.7 only accepts a per-domain SM count through its column-
    # sharded localized_weights path (which requires intermediate_size % 256 == 0).
    # Expert-sharded bodies launch through forward_from_metadata on each domain
    # stream without an SM-count override until FlashInfer exposes one.
    try:
        for stream, slot, scratch, local in zip(
            streams, slots, workspaces, options, strict=True
        ):
            with torch.cuda.stream(stream):
                body_runner.forward_from_metadata(inputs, body, slot, scratch, **local)
    finally:
        for stream in streams:
            caller.wait_stream(stream)
    return output, weights, routing.expanded_idx_to_permuted_idx
