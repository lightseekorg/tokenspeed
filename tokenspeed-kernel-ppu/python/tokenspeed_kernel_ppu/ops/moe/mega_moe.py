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

"""Native W4A4 MegaMoE on T-HEAD PPU."""

from __future__ import annotations

from functools import partial
from weakref import WeakSet

import torch
import torch.distributed as dist
from tokenspeed_kernel_ppu.thirdparty import sail

_warmed_buffers: WeakSet = WeakSet()


def _buffer(plan, w, workspace_region):
    group = plan["process_group"]
    if group is None:
        group = dist.group.WORLD
    if group is None:
        raise RuntimeError("PPU MegaMoE requires an initialized EP process group")
    if group.size() != w.ep_size or group.rank() != w.ep_rank:
        raise ValueError("PPU MegaMoE process group must match the expert shard")
    return sail.get_buffer(
        group,
        w.w13_weight.device,
        w.num_experts,
        plan["persistent_max_num_tokens_per_gpu"],
        w.top_k,
        w.hidden_size,
        w.intermediate_size,
        workspace_region=workspace_region,
    )


def process_weights(plan, w, *, get_broker, workspace_region, live_requests) -> None:
    """Pack expert tensors and reserve persistent state before graph capture."""

    validate_weights(plan, w)
    get_broker().preprocess(
        (
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            partial(prepare_weights, workspace_region=workspace_region),
        ),
        w,
    )
    _buffer(plan, w, workspace_region)
    with workspace_region():
        live_requests(w.w13_weight.device)


def validate_weights(plan: dict, w: torch.nn.Module) -> None:
    """Check the collective geometry before transforming packed weights."""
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


def prepare_weights(
    w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, *, workspace_region
):
    """Return both SwiGLU projections in the collective's native layout."""
    deep_gemm = sail.get_deep_gemm(
        w13_weight.device.index, workspace_region=workspace_region
    )
    first, second = deep_gemm.transform_weights_for_mega_moe(
        (w13_weight, w13_weight_scale),
        (w2_weight, w2_weight_scale),
        activation="swiglu",
    )
    return dict(
        w13_weight=first[0],
        w13_weight_scale=first[1],
        w2_weight=second[0],
        w2_weight_scale=second[1],
    )


def validate_input(plan, x, w, topk_ids, topk_weights):
    """Check the input and route shapes before acquiring a symmetric buffer."""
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


def apply(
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
    *,
    workspace_region,
    live_requests,
) -> torch.Tensor:
    """Collectively dispatch local rows and return fully combined BF16 rows.

    All EP ranks participate, including ranks with zero input rows. The
    existing runner's live/padded request pair masks graph filler routes.
    """
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import mxfp4_expert_weights
    from tokenspeed_kernel_ppu.ops.moe.routing import mask_routes

    if not do_finalize or enable_pdl:
        raise ValueError("PPU MegaMoE requires full finalization without PDL")
    validate_input(plan, x, w, topk_ids, topk_weights)
    buffer = _buffer(plan, w, workspace_region)
    requests = live_requests(x.device)
    deep_gemm = sail.get_deep_gemm(x.device.index, workspace_region=workspace_region)
    ids = mask_routes(topk_ids, requests)
    output = torch.empty_like(x)
    w13, w2 = mxfp4_expert_weights(w)
    deep_gemm.mega_moe_pre_dispatch(
        x,
        ids,
        topk_weights.float().contiguous(),
        buffer.x,
        buffer.x_sf,
        buffer.topk_idx,
        buffer.topk_weights,
        num_tokens=x.shape[0],
        group_size=32,
        mma_type="fp4xfp4",
    )
    deep_gemm.fp4_fp4_mega_moe(
        output,
        w13,
        w2,
        buffer,
        recipe=(1, 1, 32),
        activation="swiglu",
        activation_clamp=None,
        fast_math=plan["fast_math"],
    )
    return output


def warmup(plan, w, *, workspace_region, warmup_m_values, apply):
    """Warm the empty-rank case and the shared DeepGEMM tile schedule."""
    buffer = _buffer(plan, w, workspace_region)
    if buffer in _warmed_buffers:
        return
    capacity = plan["persistent_max_num_tokens_per_gpu"]
    row_counts = warmup_m_values(capacity)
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
    for rows in (0, *row_counts):
        apply(plan, x[:rows], w, None, scores[:rows], ids[:rows])
    _warmed_buffers.add(buffer)
