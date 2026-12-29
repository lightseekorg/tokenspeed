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

"""JIT module of the stand-alone TRT-LLM-gen block-scaled batched GEMM.

It reuses the stock TRT-LLM MoE JIT spec (flags, includes, the batched-GEMM
runner and its support sources) and replaces the fused-MoE launcher with
``trtllm_block_scaled_bmm.cu``. The GEMM kernels are FlashInfer's published
cubins, fetched through its cubin loader.
"""

from dataclasses import dataclass, replace
from enum import IntEnum
from functools import cache, lru_cache
from pathlib import Path

import torch

# The stock spec's sources this module links: the runner and its support code.
_RUNNER_SOURCES = frozenset(
    {
        "trtllm_batched_gemm_runner.cu",
        "envUtils.cpp",
        "logger.cpp",
        "stringUtils.cpp",
        "tllmException.cpp",
    }
)


def load_block_scaled_bmm_module(device=None):
    """Compile and load on first use, before CUDA graph capture."""
    return _load_block_scaled_bmm_module(torch.cuda.get_device_capability(device))


@cache
def _load_block_scaled_bmm_module(capability):
    from flashinfer.jit.cubin_loader import setup_cubin_loader
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    spec = gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=capability == (10, 7))
    sources = [path for path in spec.sources if Path(path).name in _RUNNER_SOURCES]
    if len(sources) != len(_RUNNER_SOURCES):
        raise RuntimeError("Unsupported FlashInfer TRT-LLM JIT source list")
    spec = replace(
        spec,
        name=f"tokenspeed_trtllm_block_scaled_bmm_sm{capability[0]}{capability[1]}_v2",
        sources=[*sources, Path(__file__).resolve().with_suffix(".cu")],
    )
    module = spec.build_and_load()
    for path in spec.get_library_paths():
        setup_cubin_loader(str(path))
    return module


class BlockScaleMode(IntEnum):
    """Scale contract of the native expert GEMM."""

    MXFP8 = 0
    NVFP4_PER_TOKEN = 1
    NVFP4_PER_EXPERT = 2


@dataclass(frozen=True)
class NativeFc2Plan:
    """Native FC2 config and scratch bytes for one routing geometry."""

    config: int
    workspace_bytes: int


def allocate_native_fc2_operand(
    rows: int, width: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Allocate physical rows for a native FC2 input or output, including TMA padding."""
    # Match TRT-LLM's maybeGetMinTokenCount. Its TMA kernels can touch the
    # first 128 KiB from an operand base even when only one tile is routed.
    row_bytes = width * dtype.itemsize
    storage_rows = max(rows, (128 * 1024 + row_bytes - 1) // row_bytes)
    return torch.empty((storage_rows, width), dtype=dtype, device=device)


def native_routing_row_capacity(
    num_tokens: int, top_k: int, num_experts: int, tile: int
) -> int:
    """Return the native router's worst-case padded row count in its int32 ABI."""
    if min(num_tokens, top_k, num_experts, tile) <= 0:
        raise ValueError("native routing requires positive dimensions")
    expanded = num_tokens * top_k
    # FI's getMaxPermutedPaddedCount first gives each reachable expert one
    # tile, then adds one tile for every full tile of remaining routes.
    filled = min(num_experts, expanded)
    padded = (filled + (expanded - filled) // tile) * tile
    # The canonical permutation also allocates one guard element.
    if max(expanded, num_experts, padded + 1) > 2**31 - 1:
        raise ValueError("native routing exceeds the int32 row limit")
    return padded


@lru_cache(maxsize=4096)
def prepare_native_fc2(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    device: torch.device,
) -> NativeFc2Plan:
    """Select an unsplit, R128c4 NVFP4 down projection on this device.

    The dimensions describe unexpanded tokens, local weights [E, H, I] and
    the number of routes per token. The plan retains no tensors. Warm the
    shape once outside CUDA graph capture.
    """
    tile = 128
    native_routing_row_capacity(num_tokens, top_k, num_local_experts, tile)
    if min(hidden_size, intermediate_size) < 1:
        raise ValueError("native FC2 requires positive dimensions")
    if max(hidden_size, intermediate_size) >= 2**31:
        raise ValueError("native FC2 exceeds the TRT-LLM int32 geometry")
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm native FC2 before CUDA graph capture")
        module = load_block_scaled_bmm_module(device)
        # Replicate Gemm2::Runner's NVFP4 options: G2 alpha is per expert,
        # no per-row scale. In this mode the selector requires R128c4 on A/B.
        args = (
            BlockScaleMode.NVFP4_PER_EXPERT,
            tile,
            hidden_size,
            intermediate_size,
            num_local_experts,
            num_tokens,
            top_k,
        )
        config = module.block_scaled_bmm_config(*args)
        return NativeFc2Plan(config, module.block_scaled_bmm_workspace(*args, config))


def launch_native_fc2(
    plan: NativeFc2Plan,
    *,
    activation: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    weight_scales: torch.Tensor,
    alpha: torch.Tensor,
    output: torch.Tensor,
    scratch: torch.Tensor,
    routing: object,
    num_tokens: int,
    top_k: int,
    enable_pdl: bool,
) -> None:
    """Write native BF16 FC2 rows in the same permuted order as FC1.

    Feed packed FC1 codes and R128c4 scales, shuffled native W2 and its
    block scales, FP32 per-expert alpha, the populated routing metadata,
    and a uint8 workspace of at least `plan.workspace_bytes` bytes.
    """
    codes, scales = activation
    experts, hidden, packed_width = weights.shape
    rows = codes.shape[0]
    if (
        codes.shape != (rows, packed_width)
        or scales.numel() != rows * packed_width // 8
        or weight_scales.shape != (experts, hidden, packed_width // 8)
        or alpha.numel() != experts
        or output.shape != (rows, hidden)
        or scratch.dtype != torch.uint8
        or scratch.numel() < plan.workspace_bytes
    ):
        raise ValueError("native FC2 has incompatible weights, output or workspace")
    module = load_block_scaled_bmm_module(codes.device)
    module.block_scaled_bmm(
        codes,
        scales,
        weights,
        weight_scales,
        None,
        alpha,
        output,
        routing.num_non_exiting_ctas,
        routing.total_num_padded_tokens,
        routing.cta_idx_xy_to_batch_idx,
        routing.cta_idx_xy_to_mn_limit,
        scratch,
        BlockScaleMode.NVFP4_PER_EXPERT,
        128,
        num_tokens,
        top_k,
        plan.config,
        enable_pdl,
    )
