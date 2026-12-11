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

"""PPU W4A4 MegaMoE on TokenSpeed's existing collective MoE boundary."""

from __future__ import annotations

from weakref import WeakSet

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.moe.deep_gemm import (
    mega_moe_live_requests,
    mega_moe_warmup_token_counts,
)
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty import sail_mega_moe
from tokenspeed_kernel.thirdparty.sail import available
from tokenspeed_kernel.weights import get_weight_broker
from tokenspeed_kernel.workspace import persistent_workspace_region

_warmed_buffers: WeakSet = WeakSet()


def _buffer(plan, w):
    group = plan["process_group"]
    if group is None:
        group = dist.group.WORLD
    if group is None:
        raise RuntimeError("PPU MegaMoE requires an initialized EP process group")
    if group.size() != w.ep_size or group.rank() != w.ep_rank:
        raise ValueError("PPU MegaMoE process group must match the expert shard")
    return sail_mega_moe.get_buffer(
        group,
        w.w13_weight.device,
        w.num_experts,
        plan["persistent_max_num_tokens_per_gpu"],
        w.top_k,
        w.hidden_size,
        w.intermediate_size,
    )


def ppu_mega_moe_process_weights(plan: dict, w: torch.nn.Module) -> None:
    if w.tp_size != 1:
        raise ValueError("PPU MegaMoE requires MoE TP=1")
    if w.w13_input_layout != "concatenated":
        raise ValueError("PPU MegaMoE requires raw concatenated gate/up weights")
    if plan["activation_scale_calculation_mode"] != "ceil":
        raise ValueError("PPU MegaMoE requires round-up MXFP4 activation scales")
    if not 1 <= w.top_k <= 32:
        raise ValueError("PPU MegaMoE requires top_k in [1, 32]")
    capacity = plan["persistent_max_num_tokens_per_gpu"]
    if capacity is None or capacity <= 0:
        raise ValueError("PPU MegaMoE requires a positive persistent token capacity")
    get_weight_broker().preprocess(
        (
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            sail_mega_moe.prepare_weights,
        ),
        w,
    )
    _buffer(plan, w)
    with persistent_workspace_region():
        mega_moe_live_requests(w.w13_weight.device)


@register_kernel(
    "moe",
    "apply",
    name="ppu_mxfp4_mega_moe_apply",
    solution="mega_moe",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        "weight_dtype": frozenset({"mxfp4"}),
        "activation": frozenset({"silu", "swiglu"}),
        "swiglu_form": frozenset({"standard"}),
        "activation_clamped": frozenset({False}),
        "activation_scale_calculation_mode": frozenset({"ceil"}),
        "internal_activation_dtype": frozenset({"mxfp4"}),
        "routing_mode": frozenset({"precomputed_topk"}),
        "supports_ep": frozenset({True, False}),
        "supports_all_to_all_ep": frozenset({False}),
        "supports_deferred_finalize": frozenset({False}),
        "persistent_workspace": frozenset({True}),
        "combine_order": frozenset({"rank"}),
        "expert_id_repeats": frozenset({False}),
        "supports_bias": frozenset({False}),
        "hidden_alignment": frozenset({512}),
        "ispp_alignment": frozenset({64}),
    },
    features={"cuda_graph"},
    availability=available,
    priority=Priority.SPECIALIZED,
    weight_preprocessor=ppu_mega_moe_process_weights,
)
def ppu_mxfp4_mega_moe_apply(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    num_tokens_global: int | None = None,
    max_num_tokens_per_gpu: int | None = None,
    do_finalize: bool = True,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Collectively dispatch local rows and return fully combined BF16 rows.

    All EP ranks participate, including ranks with zero input rows. The
    existing runner's live/padded request pair masks graph filler routes.
    """
    if not do_finalize or enable_pdl:
        raise ValueError("PPU MegaMoE requires full finalization without PDL")
    if x.dtype != torch.bfloat16 or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("PPU MegaMoE requires contiguous BF16 [tokens,hidden]")
    if x.shape[1] != w.hidden_size:
        raise ValueError("PPU MegaMoE input hidden dimension disagrees with weights")
    if x.shape[0] > plan["persistent_max_num_tokens_per_gpu"]:
        raise ValueError("PPU MegaMoE input exceeds its reserved token capacity")
    shape = (x.shape[0], w.top_k)
    if topk_ids is None or topk_weights is None:
        raise ValueError("PPU MegaMoE requires precomputed routes")
    if topk_ids.shape != shape or topk_weights.shape != shape:
        raise ValueError("PPU MegaMoE routes must have shape [tokens,top_k]")
    from tokenspeed_kernel_ppu.ops.moe.routing import mask_routes

    buffer = _buffer(plan, w)
    ids = mask_routes(topk_ids, mega_moe_live_requests(x.device))
    output = torch.empty_like(x)
    sail_mega_moe.run(
        x,
        ids,
        topk_weights.float().contiguous(),
        output,
        w,
        buffer,
        fast_math=plan["fast_math"],
    )
    return output


def warmup_ppu_mega_moe(plan: dict, w: torch.nn.Module) -> None:
    """Warm native tile choices and graph staging before serving requests."""
    buffer = _buffer(plan, w)
    if buffer in _warmed_buffers:
        return
    capacity = plan["persistent_max_num_tokens_per_gpu"]
    device = w.w13_weight.device
    x = torch.zeros((capacity, w.hidden_size), device=device, dtype=torch.bfloat16)
    ids = (
        torch.arange(w.top_k, device=device, dtype=torch.int32)
        .expand(capacity, -1)
        .contiguous()
    )
    scores = torch.full(
        (capacity, w.top_k), 1 / w.top_k, device=device, dtype=torch.float32
    )
    for rows in (0, *mega_moe_warmup_token_counts(capacity)):
        ppu_mxfp4_mega_moe_apply(plan, x[:rows], w, None, scores[:rows], ids[:rows])
    _warmed_buffers.add(buffer)


ppu_mxfp4_mega_moe_apply._tokenspeed_warmup = warmup_ppu_mega_moe
