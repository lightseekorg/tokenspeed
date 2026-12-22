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

"""Ascend 950 native MXFP8 (OCP E4M3FN + UE8M0 group-32) Linear and MoE primitives."""

from __future__ import annotations

import torch
import torch_npu

# OCP UE8M0 exponent bias is 127. Byte 123 represents 2^-4 = 0.0625, which
# pairs with E4M3 codes in [-0.25, 0.25] to give effective weights ~[-0.0156, 0.0156]
# so deep multi-layer dummy forward passes remain finite and well-conditioned.
_DUMMY_UE8M0_EXPONENT_BYTE = 123


def initialize_mxfp8_dummy_codes(
    param: torch.Tensor, generator: torch.Generator
) -> None:
    """Fill an E4M3FN weight parameter with bounded finite dummy values."""
    tmp = torch.empty(param.shape, dtype=torch.bfloat16, device=param.device)
    tmp.uniform_(-0.25, 0.25, generator=generator)
    param.data.copy_(tmp.to(torch.float8_e4m3fn))


def initialize_mxfp8_dummy_scales(
    param: torch.Tensor, generator: torch.Generator
) -> None:
    """Fill a UE8M0 uint8 scale parameter with a valid non-zero exponent byte."""
    del generator
    param.data.fill_(_DUMMY_UE8M0_EXPONENT_BYTE)


def ascend_mxfp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K] BF16/FP16 activations into OCP MXFP8 (E4M3FN + UE8M0[K//64, 2])."""
    return torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        axis=-1,
        round_mode="rint",
        dst_type=torch_npu.float8_e4m3fn,
        block_size=32,
        scale_alg=0,
    )


def ascend_mxfp8_swiglu_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiluAndMul (silu(left) * right) followed by OCP MXFP8 group-32 quantization."""
    return torch_npu.npu_swiglu_mx_quant(
        x.contiguous(),
        activate_dim=-1,
        activate_left=True,
        dst_type=torch_npu.float8_e4m3fn,
        round_mode="rint",
        scale_alg=0,
    )


def _normalize_mx_act_scale(
    x_scale: torch.Tensor, rows: int, k: int
) -> torch.Tensor:
    if x_scale.ndim == 3 and x_scale.shape == (rows, k // 64, 2):
        return x_scale
    if x_scale.ndim == 2 and x_scale.shape == (rows, k // 32):
        return x_scale.contiguous().view(rows, k // 64, 2)
    raise ValueError(
        f"Unexpected MXFP8 activation scale shape {tuple(x_scale.shape)} for [{rows}, {k}]"
    )


def ascend_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    block_scale: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute [M, K] x [N, K]^T using native Ascend 950 MXFP8 npu_quant_matmul."""
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError("Ascend MXFP8 linear expects 2D input and weight tensors")
    m, k = x.shape
    n, wk = weight.shape
    if wk != k or k % 64 != 0:
        raise ValueError(
            f"Ascend MXFP8 linear requires matching K divisible by 64, got x={x.shape}, w={weight.shape}"
        )
    if weight.dtype != torch.float8_e4m3fn or weight_scale_inv.dtype != torch.uint8:
        raise TypeError("Ascend MXFP8 linear requires E4M3FN weights and uint8 UE8M0 scales")
    out_dtype = output_dtype or (
        x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    )
    if m == 0:
        if out is not None:
            return out
        return torch.empty((0, n), dtype=out_dtype, device=x.device)

    if block_scale is not None:
        if x.dtype != torch.float8_e4m3fn:
            raise TypeError("Prequantized MXFP8 input must be float8_e4m3fn")
        xq = x.contiguous()
        xs = _normalize_mx_act_scale(block_scale, m, k)
    else:
        xq, xs = ascend_mxfp8_quantize(x)

    w_t = weight.t()
    ws_t = weight_scale_inv.view(n, k // 64, 2).transpose(0, 1)
    y = torch_npu.npu_quant_matmul(
        xq,
        w_t,
        ws_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=xs,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=out_dtype,
        group_sizes=[1, 1, 32],
    )
    if bias is not None:
        y = y + bias.to(dtype=out_dtype)
    if out is not None:
        out.copy_(y)
        return out
    return y


def ascend_mxfp8_process_moe_weights(*, plan: dict, w: torch.nn.Module) -> None:
    """Validate canonical MXFP8 expert weights and cache zero-copy GMM views."""
    del plan
    if getattr(w, "_ascend_mxfp8_moe_weights_processed", False):
        return
    local_experts = int(w.num_local_experts)
    hidden = int(w.hidden_size)
    inter = int(w.intermediate_size)
    if hidden % 64 != 0 or inter % 64 != 0:
        raise ValueError(
            f"Ascend MXFP8 MoE requires hidden ({hidden}) and intermediate ({inter}) divisible by 64"
        )
    expected = (
        (local_experts, 2 * inter, hidden),
        (local_experts, hidden, inter),
        (local_experts, 2 * inter, hidden // 32),
        (local_experts, hidden, inter // 32),
    )
    actual = (
        tuple(w.w13_weight.shape),
        tuple(w.w2_weight.shape),
        tuple(w.w13_weight_scale_inv.shape),
        tuple(w.w2_weight_scale_inv.shape),
    )
    if actual != expected:
        raise ValueError(
            f"Ascend MXFP8 MoE weights must use canonical layouts {expected}, got {actual}"
        )
    if w.w13_weight.dtype != torch.float8_e4m3fn or w.w2_weight.dtype != torch.float8_e4m3fn:
        raise TypeError("Ascend MXFP8 MoE weights must be float8_e4m3fn")
    if (
        w.w13_weight_scale_inv.dtype != torch.uint8
        or w.w2_weight_scale_inv.dtype != torch.uint8
    ):
        raise TypeError("Ascend MXFP8 MoE scales must be uint8 (UE8M0)")

    w13_t = w.w13_weight.data.transpose(1, 2)
    w13s_t = w.w13_weight_scale_inv.data.view(
        local_experts, 2 * inter, hidden // 64, 2
    ).transpose(1, 2)
    w2_t = w.w2_weight.data.transpose(1, 2)
    w2s_t = w.w2_weight_scale_inv.data.view(
        local_experts, hidden, inter // 64, 2
    ).transpose(1, 2)
    w._ascend_mxfp8_moe_state = (w13_t, w13s_t, w2_t, w2s_t)
    w._ascend_mxfp8_moe_weights_processed = True


def ascend_mxfp8_precomputed_moe_apply(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    num_tokens_global: int | None = None,
    max_num_tokens_per_gpu: int | None = None,
    do_finalize: bool = True,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Apply native Ascend 950 MXFP8 grouped-matmul experts with fused SwiGLU+MX quant."""
    del router_logits, num_tokens_global, max_num_tokens_per_gpu, enable_pdl
    if not do_finalize:
        raise ValueError("Ascend MXFP8 MoE does not support deferred finalization")
    if topk_weights is None or topk_ids is None:
        raise ValueError("Ascend MXFP8 MoE requires precomputed top-k tensors")
    if x.ndim != 2 or topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("x and top-k tensors must be rank-2")
    if topk_ids.shape[0] != x.shape[0] or topk_ids.shape[1] == 0:
        raise ValueError("top-k tensors must have shape [tokens, top_k > 0]")
    if x.dtype != torch.bfloat16 or x.device.type != "npu":
        raise TypeError("Ascend MXFP8 MoE requires BF16 NPU hidden states")
    if topk_ids.device != x.device or topk_weights.device != x.device:
        raise ValueError("top-k tensors and hidden states must share a device")
    if plan.get("activation") not in {"silu", "swiglu"}:
        raise ValueError("Ascend MXFP8 MoE supports standard SwiGLU only")
    if not getattr(w, "_ascend_mxfp8_moe_weights_processed", False):
        ascend_mxfp8_process_moe_weights(plan=plan, w=w)
    if x.shape[0] == 0:
        return torch.empty_like(x)

    w13_t, w13s_t, w2_t, w2s_t = w._ascend_mxfp8_moe_state
    local_experts = int(w.num_local_experts)
    num_experts = int(w.num_experts)
    expert_lo = int(w.ep_rank) * local_experts
    expert_hi = expert_lo + local_experts
    if expert_hi > num_experts or int(w.ep_size) <= 0:
        raise ValueError("Ascend local-expert routing requires contiguous EP ownership")

    ids = topk_ids.to(torch.int32)
    routing_num_experts = num_experts
    if int(w.ep_size) == 1:
        routing_num_experts += int(plan.get("num_zero_experts", 0))

    expanded, row_indices, expert_counts, _ = torch_npu.npu_moe_init_routing_v2(
        x,
        ids,
        scale=None,
        active_num=ids.numel(),
        expert_num=routing_num_experts,
        quant_mode=-1,
        active_expert_range=[expert_lo, expert_hi],
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        row_idx_type=0,
        drop_pad_mode=0,
    )
    if expanded.shape[0] == 0:
        return torch.zeros_like(x)

    eq, es = ascend_mxfp8_quantize(expanded)
    hidden = torch_npu.npu_grouped_matmul(
        [eq],
        [w13_t],
        scale=[w13s_t],
        scale_dtype=torch_npu.float8_e8m0fnu,
        per_token_scale=[es],
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        group_list=expert_counts,
        split_item=3,
        group_type=0,
        group_list_type=1,
        output_dtype=torch.bfloat16,
    )[0]
    aq, as_ = ascend_mxfp8_swiglu_quant(hidden)
    hidden = torch_npu.npu_grouped_matmul(
        [aq],
        [w2_t],
        scale=[w2s_t],
        scale_dtype=torch_npu.float8_e8m0fnu,
        per_token_scale=[as_],
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        group_list=expert_counts,
        split_item=3,
        group_type=0,
        group_list_type=1,
        output_dtype=torch.bfloat16,
    )[0]
    return torch_npu.npu_moe_finalize_routing(
        hidden.unsqueeze(1),
        None,
        None,
        None,
        topk_weights.float(),
        row_indices,
        ids,
        3,
    )


__all__ = [
    "ascend_mxfp8_linear",
    "ascend_mxfp8_precomputed_moe_apply",
    "ascend_mxfp8_process_moe_weights",
    "ascend_mxfp8_quantize",
    "ascend_mxfp8_swiglu_quant",
    "initialize_mxfp8_dummy_codes",
    "initialize_mxfp8_dummy_scales",
]
