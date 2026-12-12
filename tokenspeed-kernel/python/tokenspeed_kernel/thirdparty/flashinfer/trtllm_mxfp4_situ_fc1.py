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

"""JIT module of the fused MoE's stand-alone trtllm-gen MXFP4 SiTU FC1 and FC2.

It reuses the stock TRT-LLM MoE JIT spec (flags, includes, the batched-GEMM
runner and its support sources) with ``trtllm_mxfp4_situ_fc1.cu`` as its
launcher, so a caller can run the fused MoE's FC1 cubin by its config index,
feed another FC2, and query or launch the FC2 config that FC2 must match.
"""

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import torch

_RUNNER_SOURCES = frozenset(
    {
        "trtllm_batched_gemm_runner.cu",
        "envUtils.cpp",
        "logger.cpp",
        "stringUtils.cpp",
        "tllmException.cpp",
    }
)


@dataclass(frozen=True)
class Fc2Config:
    """What a replacement for one trtllm-gen FC2 config must reproduce.

    Attributes:
        input_scale_layout: Layout ("8x4", "128x4", ...) of the MXFP8 input's scales.
        mma_k: K of each block-scaled MMA instruction.
        k_slices: CTAs that split K (split-K slices or a K-split cluster); 1 when one
            CTA accumulates all of K in order.
    """

    input_scale_layout: str
    mma_k: int
    k_slices: int


def load_mxfp4_situ_fc1_module(device: torch.device):
    """Compile (first use only, before CUDA graph capture) and load the module.

    Args:
        device: CUDA device whose capability selects the cubin family.

    Returns:
        The TVM-FFI module.
    """
    return _load(torch.cuda.get_device_capability(device))


@cache
def _load(capability):
    from flashinfer.jit.cubin_loader import setup_cubin_loader
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    spec = gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=capability == (10, 7))
    sources = [path for path in spec.sources if Path(path).name in _RUNNER_SOURCES]
    if len(sources) != len(_RUNNER_SOURCES):
        raise RuntimeError("Unsupported FlashInfer TRT-LLM JIT source list")
    spec = replace(
        spec,
        name=f"tokenspeed_trtllm_mxfp4_situ_fc1_sm{capability[0]}{capability[1]}_v4",
        sources=[*sources, Path(__file__).resolve().with_suffix(".cu")],
    )
    module = spec.build_and_load()
    for path in spec.get_library_paths():
        setup_cubin_loader(str(path))
    return module


@cache
def fc2_config(tile: int, config: int, device_index: int) -> Fc2Config:
    """Describe a trtllm-gen MXFP4 FC2 config.

    Args:
        tile: Route tile rows of the config.
        config: Batched-GEMM config index.
        device_index: CUDA device the config runs on.

    Returns:
        Its input scale layout, MMA K and K slices.
    """
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device_index))
    mma_k, split_k, cluster_z = (int(v) for v in module.mxfp4_gemm_config_k(config))
    return Fc2Config(
        input_scale_layout=str(module.mxfp4_fc2_input_sf_layout(tile, config)),
        mma_k=mma_k,
        k_slices=max(split_k, cluster_z),
    )


@cache
def fc2_tile_configs(tile: int, device_index: int) -> tuple[int, ...]:
    """List every trtllm-gen MXFP4 FC2 config of a route tile, whatever the call shape.

    Args:
        tile: Route tile rows.
        device_index: CUDA device the configs run on.

    Returns:
        Their batched-GEMM config indices.
    """
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device_index))
    return tuple(int(config) for config in module.mxfp4_tile_configs(2, tile))


@cache
def gemm_config_name(config: int, device_index: int) -> str:
    """Name the kernel function of a batched-GEMM config.

    Args:
        config: Batched-GEMM config index.
        device_index: CUDA device the config runs on.

    Returns:
        The cubin function name the config launches.
    """
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device_index))
    return str(module.mxfp4_gemm_config_name(config))


@cache
def situ_workspace_bytes(
    gemm: int,
    tile: int,
    hidden: int,
    intermediate: int,
    experts: int,
    tokens: int,
    top_k: int,
    config: int,
    device_index: int,
) -> int:
    """Size the scratch of one FC1 (``gemm`` 1) or FC2 (``gemm`` 2) launch.

    Args:
        gemm: 1 for the SiTU FC1, 2 for the FC2.
        tile: Route tile rows.
        hidden: Model hidden size.
        intermediate: Expert intermediate size per partition.
        experts: Local experts.
        tokens: Tokens of the call.
        top_k: Experts per token.
        config: Batched-GEMM config index.
        device_index: CUDA device of the launch.

    Returns:
        Workspace bytes (0 when the config needs none).
    """
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device_index))
    return int(
        module.mxfp4_situ_workspace(
            gemm, tile, hidden, intermediate, experts, tokens, top_k, config
        )
    )


def launch_mxfp4_situ_fc1(
    *,
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weights: torch.Tensor,
    weight_scales: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    output: torch.Tensor,
    output_scales: torch.Tensor,
    routing: object,
    workspace: torch.Tensor,
    top_k: int,
    config: int,
    enable_pdl: bool,
) -> None:
    """Write permuted MXFP8 FC1 rows and their scales for populated routing metadata.

    Args:
        x: [tokens, hidden] MXFP8 MoE input.
        x_scale: Its block scales.
        weights: Shuffled [experts, 2I, hidden / 2] E2M1 W13.
        weight_scales: Their block scales.
        alpha: Per-expert SiTU alpha.
        beta: Per-expert SiTU beta.
        output: [rows, I] MXFP8 FC1 output in permuted route order.
        output_scales: Its R8c4 or R128c4 scales, as ``config`` writes them.
        routing: Filled trtllm-gen routing slot whose tile matches ``config``.
        workspace: Scratch of ``situ_workspace_bytes(1, ...)`` bytes.
        top_k: Experts per token.
        config: Batched-GEMM config index of the FC1.
        enable_pdl: Launch as a programmatic dependent.
    """
    load_mxfp4_situ_fc1_module(x.device).mxfp4_situ_fc1(
        x,
        x_scale,
        weights,
        weight_scales,
        alpha,
        beta,
        output,
        output_scales,
        routing.permuted_idx_to_token_idx,
        routing.num_non_exiting_ctas,
        routing.total_num_padded_tokens,
        routing.cta_idx_xy_to_batch_idx,
        routing.cta_idx_xy_to_mn_limit,
        workspace,
        routing.tile_n,
        top_k,
        config,
        enable_pdl,
    )


def launch_mxfp4_fc2(
    *,
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weights: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    num_tiles: torch.Tensor,
    num_padded: torch.Tensor,
    workspace: torch.Tensor,
    tile: int,
    tokens: int,
    top_k: int,
    config: int,
) -> None:
    """Run the trtllm-gen FC2 config alone on permuted FC1 rows.

    Args:
        x: [rows, I] MXFP8 FC1 output in permuted route order.
        x_scale: Its scales in the config's input scale layout.
        weights: Shuffled [experts, hidden, I / 2] E2M1 W2.
        weight_scales: Their block scales.
        output: [rows, hidden] BF16 output.
        tile_expert: int32 local expert of each ``tile``-row route tile.
        tile_limit: int32 exclusive row limit of each route tile.
        num_tiles: int32 [1] count of route tiles.
        num_padded: int32 [1] padded routed rows.
        workspace: Scratch of ``situ_workspace_bytes(2, ...)`` bytes.
        tile: Route tile rows of ``config``.
        tokens: Tokens of the routed call.
        top_k: Experts per token.
        config: Batched-GEMM config index of the FC2.
    """
    load_mxfp4_situ_fc1_module(x.device).mxfp4_fc2(
        x,
        x_scale,
        weights,
        weight_scales,
        output,
        num_tiles,
        num_padded,
        tile_expert,
        tile_limit,
        workspace,
        tokens,
        tile,
        top_k,
        config,
        False,
    )
