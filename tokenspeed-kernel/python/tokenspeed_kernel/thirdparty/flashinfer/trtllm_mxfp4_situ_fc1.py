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

"""JIT module of the stand-alone trtllm-gen MXFP4 SiTU FC1.

It reuses the stock TRT-LLM MoE JIT spec (flags, includes, the batched-GEMM
runner and its support sources) with ``trtllm_mxfp4_situ_fc1.cu`` as its
launcher, so a caller can run the fused MoE's FC1 cubin by its config index
and feed another FC2.
"""

from dataclasses import replace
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


def load_mxfp4_situ_fc1_module(device: torch.device):
    """Compile and load on first use, before CUDA graph capture."""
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
        name=f"tokenspeed_trtllm_mxfp4_situ_fc1_sm{capability[0]}{capability[1]}_v2",
        sources=[*sources, Path(__file__).resolve().with_suffix(".cu")],
    )
    module = spec.build_and_load()
    for path in spec.get_library_paths():
        setup_cubin_loader(str(path))
    return module


@cache
def fc2_input_scale_layout(tile: int, fc2_config: int, device_index: int) -> str:
    """Scale layout ("8x4", "128x4", ...) the trtllm-gen FC2 config reads its MXFP8 input in."""
    return str(
        load_mxfp4_situ_fc1_module(
            torch.device("cuda", device_index)
        ).mxfp4_fc2_input_sf_layout(tile, fc2_config)
    )


@cache
def fc2_mma_k(fc2_config: int, device_index: int) -> int:
    """K of each block-scaled MMA instruction the trtllm-gen FC2 config issues."""
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device_index))
    return int(module.mxfp4_fc2_mma_k(fc2_config))


@cache
def fc1_workspace_bytes(
    tile: int,
    hidden: int,
    intermediate: int,
    experts: int,
    tokens: int,
    top_k: int,
    config: int,
    device_index: int,
) -> int:
    """Scratch bytes of one FC1 launch geometry."""
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device_index))
    return int(
        module.mxfp4_situ_fc1_workspace(
            tile, hidden, intermediate, experts, tokens, top_k, config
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

    ``x``/``x_scale`` are the MoE's MXFP8 input and its scales, ``weights`` the
    shuffled [E, 2I, H/2] E2M1 W13 with its block scales, ``alpha``/``beta``
    the per-expert SiTU parameters, and ``routing`` a filled trtllm-gen routing
    slot whose tile matches ``config``.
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
