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

"""Softmax top-k routing fused into the A4W4 MoE preparation launch (gfx950).

The decode A4W4 MoE runs ``gluon_softmax_topk_gfx950`` and then
``gluon_mxfp4_a4w4_moe_apply_prep_gfx950``: the prep launch quantizes the
tokens and one extra program groups the routes by expert from the top-k ids the
first launch stored. Both small launches are latency bound, and the ids
travel through global memory between them.

``gluon_softmax_topk_mxfp4_a4w4_moe_apply_prep_gfx950`` does both in one launch:
the quantization programs read only the tokens, and the routing programs (one
wave per row) select the experts of their rows and publish the ids with
write-through stores. The last routing program to arrive, counted by one
zeroed counter that it resets, groups all routes by expert. A single program
selecting every row's experts was slower (about a microsecond per pass of
rows), so only the grouping waits for the others.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.mxfp4_gemm import (
    _GROUPED_MAX_ROUTES,
    _PREP_WARPS,
    _QUANT_BLOCK_K,
    _QUANT_BLOCK_M,
    _group_routes_one_program,
    _quantize_rows_program,
    launch_gluon_mxfp4_a4w4_moe_apply_gfx950,
    prepare_gluon_mxfp4_a4w4_moe_routing_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import n16_mxfp4_shape
from tokenspeed_kernel_amd.ops.gfx950.moe.softmax_topk import (
    _load_logits_tile,
    _softmax_topk_tile,
)

cdna4 = gl.amd.cdna4

__all__ = [
    "MAX_ROUTED_ROUTES",
    "launch_gluon_mxfp4_a4w4_routed_moe_apply_gfx950",
]

# Most routes (tokens * top_k) the fused launch takes: those one program groups.
MAX_ROUTED_ROUTES = _GROUPED_MAX_ROUTES

# Waves of the launch, the prep launch's (the prepared routing's route blocks
# are whole chunks of them); each routing program selects one row per wave.
_WARPS = _PREP_WARPS
_MAX_EXPERTS = 1024
_MAX_TOPK = 32


def _route_prep_launch_metadata(grid, kernel, args):
    m = args["M"]
    k = args["K"]
    e = args["E"]
    top_k = args["TOP_K"]
    return {
        "name": kernel.name,
        # BF16 rows in, E2M1 rows and scales out; logits in, weights out; the
        # grouping writes one sorted row per route.
        "bytes": m * k * 2
        + m * (k // 2 + k // 32)
        + m * e * args["logits_ptr"].element_size()
        + m * top_k * 4
        + m * top_k * 4,
        "flops32": m * e * (top_k + 2),
    }


@gluon.jit(launch_metadata=_route_prep_launch_metadata, do_not_specialize=("M",))
def gluon_softmax_topk_mxfp4_a4w4_moe_apply_prep_gfx950(
    x_ptr,
    xq_ptr,
    xs_ptr,
    logits_ptr,
    weights_ptr,
    ids_ptr,
    sorted_ids_ptr,
    panel_experts_ptr,
    num_valid_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    counter_ptr,
    M,
    stride_xm,
    stride_lm,
    stride_wm,
    stride_im,
    routed_scaling_factor,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    E: gl.constexpr,
    EP: gl.constexpr,
    TOP_K: gl.constexpr,
    TKP: gl.constexpr,
    RENORMALIZE: gl.constexpr,
    PANEL: gl.constexpr,
    ROUTE_BLOCK: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
    BLOCK_VIEW: gl.constexpr,
):
    pid = gl.program_id(0)
    W: gl.constexpr = gl.num_warps()
    quant_programs = gl.cdiv(M, BLOCK_M) * (K // BLOCK_K)
    if pid >= quant_programs:
        route_program = pid - quant_programs
        num_route_programs = gl.num_programs(0) - quant_programs
        layout: gl.constexpr = gl.BlockedLayout([1, EP // 64], [1, 64], [W, 1], [1, 0])
        row_layout: gl.constexpr = gl.SliceLayout(1, layout)
        rows = route_program * W + gl.arange(0, W, layout=row_layout)
        row_ok = rows < M
        logits = _load_logits_tile(logits_ptr, rows, row_ok, stride_lm, E, EP, layout)
        weights, chosen, slot = _softmax_topk_tile(
            logits,
            row_ok,
            routed_scaling_factor,
            E,
            EP,
            TOP_K,
            TKP,
            RENORMALIZE,
            layout,
            layout,
        )
        slot_mask = gl.expand_dims(row_ok, 1) & (slot < TOP_K)
        cdna4.buffer_store(
            weights,
            weights_ptr,
            gl.expand_dims(rows * stride_wm, 1) + slot,
            mask=slot_mask,
        )
        # Publish the ids without an acq_rel atomic (see the split-K GEMM): the
        # write-through stores complete (vmcnt), the barrier orders every
        # wave's stores before the counter bump.
        cdna4.buffer_store(
            chosen,
            ids_ptr,
            gl.expand_dims(rows * stride_im, 1) + slot,
            mask=slot_mask,
            cache=".wt",
        )
        wait_vmem()
        gl.barrier()
        old = gl.atomic_add(counter_ptr, 1, sem="relaxed", scope="gpu")
        if old != num_route_programs - 1:
            return
        # The last program groups every route, reading the other XCDs' ids
        # from memory (see ``_group_routes_one_program``).
        gl.store(counter_ptr, 0)
        _group_routes_one_program(
            ids_ptr,
            sorted_ids_ptr,
            panel_experts_ptr,
            num_valid_ids_ptr,
            groups_ptr,
            num_groups_ptr,
            M,
            E,
            TOP_K,
            PANEL,
            ROUTE_BLOCK // (64 * W),
            EXPERT_PAD,
            BLOCK_VIEW,
        )
        return
    _quantize_rows_program(
        x_ptr, xq_ptr, xs_ptr, pid, M, stride_xm, K, BLOCK_M, BLOCK_K
    )


def launch_gluon_mxfp4_a4w4_routed_moe_apply_gfx950(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
    do_finalize: bool,
    counters: torch.Tensor,
    *,
    swiglu_limit: float,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, None]:
    """Run the dynamic-MXFP4 A4W4 SiLU MoE, routing by softmax top-k in the
    preparation launch.

    Selects the experts exactly as ``gluon_softmax_topk_gfx950`` does, fills
    the experts' prepared routing in the same launch and then runs the stages
    of ``launch_gluon_mxfp4_a4w4_moe_apply_gfx950``.

    Args:
        x: BF16 tokens ``[M, H]`` with unit stride along ``H``.
        w13, w13_scale, w2, w2_scale: N16 banks from
            ``n16_weights.preprocess_n16_mxfp4_weights``.
        router_logits: FP16, BF16 or FP32 logits ``[M, E]`` with unit stride
            along ``E``.
        top_k: Experts per token.
        renormalize: Normalize the selected weights to sum to one.
        routed_scaling_factor: Scale applied to every selected weight.
        do_finalize: Combine the routes into the token rows; otherwise
            return ``(route_outputs, route_weights, None)``.
        counters: One zeroed int32 arrival counter; the launch leaves it
            zeroed.
        swiglu_limit, shared: As ``launch_gluon_mxfp4_a4w4_moe_apply_gfx950``.

    Returns:
        As ``launch_gluon_mxfp4_a4w4_moe_apply_gfx950``.
    """
    num_tokens, hidden = x.shape
    num_experts, weight_hidden, inter = n16_mxfp4_shape(w13, w13_scale, w2, w2_scale)
    if (
        router_logits.ndim != 2
        or router_logits.shape != (num_tokens, num_experts)
        or router_logits.stride(1) != 1
        or router_logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not router_logits.is_cuda
    ):
        raise ValueError(
            "A4W4 routed MoE requires FP16/BF16/FP32 router logits "
            f"[{num_tokens}, {num_experts}] with unit expert stride, got "
            f"{router_logits.dtype} {tuple(router_logits.shape)}"
        )
    if num_experts > _MAX_EXPERTS or not 0 < top_k <= min(num_experts, _MAX_TOPK):
        raise ValueError(
            f"A4W4 routed MoE supports at most {_MAX_EXPERTS} experts and "
            f"top_k in [1, min(experts, {_MAX_TOPK})], got {num_experts}, {top_k}"
        )
    if x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError("A4W4 MoE requires BF16 activations with unit inner stride")
    if weight_hidden != hidden or hidden % 512:
        raise ValueError("A4W4 MoE weights do not match the activation width")
    num_routes = num_tokens * top_k
    if num_routes > MAX_ROUTED_ROUTES:
        raise ValueError(
            f"A4W4 routed MoE groups at most {MAX_ROUTED_ROUTES} routes in one "
            f"program, got {num_routes}"
        )
    device = x.device
    topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    prepared = prepare_gluon_mxfp4_a4w4_moe_routing_gfx950(
        num_tokens, hidden, inter, top_k, num_experts, device
    )
    if prepared is not None:
        quant_programs = triton.cdiv(num_tokens, _QUANT_BLOCK_M) * (
            hidden // _QUANT_BLOCK_K
        )
        route_programs = triton.cdiv(num_tokens, _WARPS)
        gluon_softmax_topk_mxfp4_a4w4_moe_apply_prep_gfx950[
            (quant_programs + route_programs,)
        ](
            x,
            prepared.xq,
            prepared.xs,
            router_logits,
            topk_weights,
            topk_ids,
            prepared.sorted_ids,
            prepared.panel_experts,
            prepared.num_valid_ids,
            prepared.groups,
            prepared.num_groups,
            counters,
            num_tokens,
            x.stride(0),
            router_logits.stride(0),
            topk_weights.stride(0),
            topk_ids.stride(0),
            float(routed_scaling_factor),
            K=hidden,
            BLOCK_M=_QUANT_BLOCK_M,
            BLOCK_K=_QUANT_BLOCK_K,
            E=num_experts,
            EP=max(64, triton.next_power_of_2(num_experts)),
            TOP_K=top_k,
            TKP=triton.next_power_of_2(top_k),
            RENORMALIZE=bool(renormalize),
            PANEL=prepared.panel,
            # Power-of-two route blocks share compilations.
            ROUTE_BLOCK=prepared.route_block,
            EXPERT_PAD=prepared.expert_pad,
            BLOCK_VIEW=prepared.block_view,
            num_warps=_WARPS,
            **extern_compile_options(),
        )
    return launch_gluon_mxfp4_a4w4_moe_apply_gfx950(
        x,
        w13,
        w13_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        do_finalize,
        swiglu_limit=swiglu_limit,
        shared=shared,
        prepared=prepared,
    )
