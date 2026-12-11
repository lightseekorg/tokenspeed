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

"""Optional T-HEAD DeepGEMM entry points; no SGLang runtime dependency."""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.workspace import persistent_workspace_region


def available() -> bool:
    return has_optional_package("deep_gemm")


@functools.cache
def _initialize_runtime(device_index: int) -> None:
    import deep_gemm

    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm PPU DeepGEMM before graph capture")
        # DeviceRuntime owns a persistent device tensor. Its first getter must
        # run in the runtime's workspace region, before any GEMM initializes it.
        with persistent_workspace_region():
            deep_gemm.get_num_sms()


def bf16_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply BF16 A by B transposed and return a BF16 result."""
    import deep_gemm

    _initialize_runtime(a.device.index)
    out = a.new_empty((a.shape[0], b.shape[0]))
    deep_gemm.bf16_gemm_nt(a, b, out)
    return out


def fp8_channel_mm(a, b, a_scale, b_scale, out) -> torch.Tensor:
    import deep_gemm

    _initialize_runtime(a.device.index)
    deep_gemm.fp8_gemm_nt((a, a_scale), (b, b_scale), out)
    return out


def prepare_mxfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    import deep_gemm

    return deep_gemm.preprocess_mxfp4_scales(scales)


def mxfp4_moe(
    x: tuple[torch.Tensor, torch.Tensor],
    w13: tuple[torch.Tensor, torch.Tensor],
    w2: tuple[torch.Tensor, torch.Tensor],
    local_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return expert-sorted rows and a complete inverse map (-1 off shard)."""
    import deep_gemm
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import use_m16_tiles

    _initialize_runtime(x[0].device.index)
    small_tiles = use_m16_tiles(x[0].shape[0], w2[0])
    config = (deep_gemm.get_num_sms(), 16, 64, 256, 16, 32, 2) if small_tiles else None
    config, counts, expert_blocks, token_ids, num_blocks, inverse, experts = (
        deep_gemm.moe_align_block_size(
            x[0], w13[0], local_ids, perchannel_quant=False, config=config
        )
    )
    alignment = counts, expert_blocks, token_ids, num_blocks, experts
    output = _aligned_experts(
        x, w13, w2, alignment, config, rows=local_ids.numel(), small_tiles=small_tiles
    )
    return output, inverse


def aligned_mxfp4_moe(x, w13, w2, alignment, *, rows: int):
    """Consume local M16 descriptors without modifying either grouped GEMM."""
    import deep_gemm

    _initialize_runtime(x[0].device.index)
    config = (deep_gemm.get_num_sms(), 16, 64, 256, 16, 32, 2)
    return _aligned_experts(x, w13, w2, alignment, config, rows=rows, small_tiles=True)


def _aligned_experts(x, w13, w2, alignment, config, *, rows: int, small_tiles: bool):
    import deep_gemm

    counts, expert_blocks, token_ids, num_blocks, experts = alignment
    intermediate = torch.empty(
        (rows, w13[0].shape[1]), dtype=torch.bfloat16, device=x[0].device
    )
    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
        x, w13, intermediate, counts, expert_blocks, token_ids, num_blocks, config
    )
    activated = deep_gemm.activation_and_mul(
        deep_gemm.ActivationMode.SILU,
        deep_gemm.QuantMode.MXFP4,
        intermediate,
        route_ids=experts,
    )
    output = torch.empty(
        (rows, w2[0].shape[1]), dtype=torch.bfloat16, device=x[0].device
    )
    if small_tiles:
        from deep_gemm.utils import SMEM_CONFIG_UNUSED

        down_config = (*config, SMEM_CONFIG_UNUSED)
    else:
        down_config = None
    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_nopad(
        activated, w2, None, output, experts, counts, configs=down_config
    )
    return output


def bf16_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    local_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return expert-sorted rows and a complete inverse map (-1 off shard)."""
    import deep_gemm

    _initialize_runtime(x.device.index)
    config, counts, expert_blocks, token_ids, num_blocks, inverse, experts = (
        deep_gemm.moe_align_block_size(x, w13, local_ids)
    )
    intermediate = torch.empty(
        (local_ids.numel(), w13.shape[1]), dtype=x.dtype, device=x.device
    )
    deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_fused(
        x, w13, intermediate, counts, expert_blocks, token_ids, num_blocks, config
    )
    activated = deep_gemm.activation_and_mul(
        deep_gemm.ActivationMode.SILU,
        deep_gemm.QuantMode.BF16,
        intermediate,
        route_ids=experts,
    )
    output = torch.empty(
        (local_ids.numel(), w2.shape[1]), dtype=x.dtype, device=x.device
    )
    deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_nopad(
        activated, w2, output, experts, counts
    )
    return output, inverse
