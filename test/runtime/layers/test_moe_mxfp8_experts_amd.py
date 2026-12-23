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

"""Load MXFP8 SiLU experts with UE8M0 scales for TP and EP shards.

The layer selects the gfx950 apply kernel. On CPU, the apply kernel uses
the Torch routes to compute each rank's partial output.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.numerics.torch.moe import mxfp8_moe_rank_partial
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.platform import ArchVersion, current_platform

from tokenspeed.runtime.layers.moe import utils as moe_utils
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.loader import build_moe_checkpoint_loader
from tokenspeed.runtime.layers.moe.schema import ExpertCheckpointSchema
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
from tokenspeed.runtime.layers.moe.utils import RoutingMethodType
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

EXPERTS, HIDDEN, INTERMEDIATE, TOP_K, TOKENS = 4, 64, 64, 2, 5
PREFIX = "model.layers.3.mlp"


@pytest.fixture
def gfx950():
    amd = dataclasses.replace(
        current_platform(), vendor="amd", arch_version=ArchVersion(9, 5)
    )
    with mock.patch("tokenspeed_kernel.selection.current_platform", return_value=amd):
        yield


@pytest.fixture
def bf16_default_dtype():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield
    torch.set_default_dtype(previous)


def _checkpoint(generator):
    """``{name: tensor}`` of every expert's MXFP8 projections, and the
    ``(codes, scale bytes)`` pairs stacked over the experts."""

    def projection(rows, width):
        values = torch.randn((EXPERTS, rows, width), generator=generator)
        codes, exponents = quantize_fp8_ue8m0_groups(
            values / width**0.5, 32, min_amax=1e-30
        )
        return codes, exponents.to(torch.uint8)

    projections = {
        "gate_proj": projection(INTERMEDIATE, HIDDEN),
        "up_proj": projection(INTERMEDIATE, HIDDEN),
        "down_proj": projection(HIDDEN, INTERMEDIATE),
    }
    tensors = {}
    for expert in range(EXPERTS):
        for name, (codes, scales) in projections.items():
            stem = f"{PREFIX}.experts.{expert}.{name}"
            tensors[f"{stem}.weight"] = codes[expert]
            tensors[f"{stem}.weight_scale_inv"] = scales[expert]
    return tensors, projections


def _layer(tp_rank, tp_size, ep_rank, ep_size) -> MoELayer:
    quant_config = Mxfp8Config.from_config(
        {
            "quant_method": "mxfp8",
            "fmt": "e4m3",
            "weight_block_size": [1, 32],
            "scale_fmt": "ue8m0",
            "activation_scheme": "dynamic",
        }
    )
    with (
        mock.patch.object(moe_utils, "MOE_BACKEND", moe_utils.MoeBackend.AUTO),
        mock.patch.object(moe_utils, "ALL2ALL_BACKEND", moe_utils.All2AllBackend.NONE),
    ):
        return MoELayer(
            top_k=TOP_K,
            num_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            quant_config=quant_config,
            layer_index=3,
            prefix=PREFIX,
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=ep_rank,
            ep_size=ep_size,
            routing_mode=None,
            persistent_max_num_tokens_per_gpu=None,
            routing_config={
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "normalize_topk_weights": True,
                "correction_bias": torch.zeros(EXPERTS, dtype=torch.float32),
                "routing_method_type": RoutingMethodType.DeepSeekV3,
                "precision_policy": "default",
                "output_scale": 1.0,
            },
        )


def _load_experts(
    layer: MoELayer, tensors: dict[str, torch.Tensor], *, ep_rank: int, ep_size: int
) -> None:
    loader = build_moe_checkpoint_loader(
        params_dict={
            f"{PREFIX}.experts.{name}": param
            for name, param in layer.named_parameters()
        },
        expert_schema=ExpertCheckpointSchema(),
        num_experts=EXPERTS,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    for name, tensor in tensors.items():
        if loader.matches(name):
            loader.load(name, tensor)
    layer.process_weights_after_loading(layer)


# (MoE TP size, EP size): TP-sharded, EP-sharded and mixed experts.
@pytest.mark.parametrize(
    "tp_size,ep_size", [(1, 1), (2, 1), (1, 2), (2, 2)], ids=lambda v: str(v)
)
def test_mxfp8_experts_load_and_return_each_ranks_partial(
    gfx950, bf16_default_dtype, tp_size, ep_size
):
    generator = torch.Generator().manual_seed(23)
    tensors, projections = _checkpoint(generator)
    x = torch.randn((TOKENS, HIDDEN), generator=generator).bfloat16()
    scores = torch.rand((TOKENS, EXPERTS), generator=generator)
    ids = scores.topk(TOP_K, dim=1).indices.to(torch.int32)
    weights = torch.rand((TOKENS, TOP_K), generator=generator) * 2.5
    local, ispp = EXPERTS // ep_size, INTERMEDIATE // tp_size
    for ep_rank in range(ep_size):
        for tp_rank in range(tp_size):
            layer = _layer(tp_rank, tp_size, ep_rank, ep_size)
            assert layer.plan["apply_kernel_name"] == (
                "gluon_mxfp8_precomputed_moe_apply"
            )
            for name, shape, dtype in (
                ("w13_weight", (local, 2 * ispp, HIDDEN), torch.float8_e4m3fn),
                ("w13_weight_scale_inv", (local, 2 * ispp, HIDDEN // 32), torch.uint8),
                ("w2_weight", (local, HIDDEN, ispp), torch.float8_e4m3fn),
                ("w2_weight_scale_inv", (local, HIDDEN, ispp // 32), torch.uint8),
            ):
                param = getattr(layer, name)
                assert (tuple(param.shape), param.dtype) == (shape, dtype)
            _load_experts(layer, tensors, ep_rank=ep_rank, ep_size=ep_size)
            partial = layer(
                hidden_states=x,
                topk_output=StandardTopKOutput(weights, ids, None),
                num_global_tokens=TOKENS,
                max_num_tokens_per_gpu=TOKENS,
                routing_staged=False,
            )

            experts = slice(ep_rank * local, (ep_rank + 1) * local)
            columns = slice(tp_rank * ispp, (tp_rank + 1) * ispp)
            groups = slice(columns.start // 32, columns.stop // 32)
            down_codes, down_scales = projections["down_proj"]
            expected = mxfp8_moe_rank_partial(
                x,
                tuple(t[experts, columns] for t in projections["gate_proj"]),
                tuple(t[experts, columns] for t in projections["up_proj"]),
                (down_codes[experts, :, columns], down_scales[experts, :, groups]),
                weights,
                ids,
                first_expert=experts.start,
            )
            torch.testing.assert_close(partial, expected, rtol=2**-7, atol=1e-6)
