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

from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
import torch.nn.functional as F

from tokenspeed.runtime.configs.ergo_config import ErgoConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.ergo_moe import ErgoRoutedExperts

register_cuda_ci(est_time=25, suite="runtime-1gpu")


def _config():
    return ErgoConfig(
        num_hidden_layers=2,
        global_attention_every_n_layers=2,
        local_attention_window=128,
        rope_theta=10000,
        rms_norm_eps=1e-12,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=2.8284271247461903,
        num_experts=6,
        moe_intermediate_size=128,
        hidden_size=64,
    )


@pytest.mark.parametrize("packed", [False, True])
def test_mixed_ep_tp_loads_official_expert_layout(packed):
    config = _config()
    mapping = Mapping(rank=3, world_size=4, moe_ep_size=2, moe_tp_size=2)
    layer = ErgoRoutedExperts(config, mapping, mxfp4=packed)
    # Rank 3 has the second half of both the expert IDs and intermediate width.
    if packed:
        up = torch.randint(256, (6, 128, 32), dtype=torch.uint8)
        down = torch.randint(256, (6, 64, 64), dtype=torch.uint8)
        up_scale = torch.randint(256, (6, 128, 2), dtype=torch.uint8)
        down_scale = torch.randint(256, (6, 64, 4), dtype=torch.uint8)
        layout = [
            (layer.up_proj, up, up[3:, 64:, :]),
            (layer.down_proj, down, down[3:, :, 32:]),
            (layer.up_proj_scale, up_scale, up_scale[3:, 64:, :]),
            (layer.down_proj_scale, down_scale, down_scale[3:, :, 2:]),
        ]
    else:
        up = torch.randn(6, 64, 128, dtype=torch.bfloat16)
        down = torch.randn(6, 128, 64, dtype=torch.bfloat16)
        layout = [
            (layer.up_proj, up, up[3:, :, 64:]),
            (layer.down_proj, down, down[3:, 64:, :]),
        ]
    norm = torch.randn(6, 64)
    layout.append((layer.expert_output_norm.scale, norm, norm))
    for param, checkpoint, expected in layout:
        param.weight_loader(param, checkpoint)
        torch.testing.assert_close(param, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.inference_mode()
def test_routed_experts_checkpoint_outputs_and_cuda_replay():
    config = _config()
    torch.manual_seed(173)
    h, i, e = config.hidden_size, config.moe_intermediate_size, config.num_experts
    up = torch.randn(e, h, i, device="cuda").div_(h**0.5).bfloat16()
    down = torch.randn(e, i, h, device="cuda").div_(i**0.5).bfloat16()
    gate = torch.randn(h, e, device="cuda").div_(h**0.5).bfloat16()
    bias = torch.linspace(-0.3, 0.3, e, device="cuda")
    scale = torch.randn(e, h, device="cuda")
    with torch.device("cuda"):
        layer = ErgoRoutedExperts(config, Mapping(rank=0), mxfp4=False)
    for name, checkpoint in (
        ("up_proj", up),
        ("down_proj", down),
        ("gate_kernel", gate),
        ("router_bias", bias),
        ("expert_output_norm.scale", scale),
    ):
        param = layer.get_parameter(name)
        loader = getattr(param, "weight_loader", default_weight_loader)
        loader(param, checkpoint)

    x = torch.randn(15, h, device="cuda", dtype=torch.bfloat16)
    layer(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = layer(x)
    for _ in range(2):
        x.normal_()
        graph.replay()
        scores = (x.float() @ gate.float()).sigmoid()
        ids = (scores + bias).topk(2).indices
        selected = scores.gather(1, ids)
        weights = (
            selected / selected.sum(-1, keepdim=True) * config.moe_routed_scaling_factor
        ).bfloat16()
        outputs = []
        for row, selected_ids in enumerate(ids.tolist()):
            normalized = []
            for expert in selected_ids:
                projected = (x[row] @ up[expert]).relu().square() @ down[expert]
                normalized.append(
                    (
                        F.rms_norm(projected.float(), (h,), eps=config.rms_norm_eps)
                        * scale[expert]
                    ).bfloat16()
                )
            outputs.append(
                (torch.stack(normalized).float() * weights[row, :, None])
                .sum(0)
                .bfloat16()
            )
        torch.testing.assert_close(result, torch.stack(outputs), atol=0.02, rtol=0.01)


def _check_mxfp4_release_resume():
    import gc
    from functools import partial

    from tokenspeed_kernel.workspace import set_zeroed_state_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    set_zeroed_state_region(partial(saver.named_region, "workspace"))
    torch.manual_seed(79)
    with saver.region("weights", enable_cpu_backup=True), torch.device("cuda"):
        layer = ErgoRoutedExperts(_config(), Mapping(rank=0), mxfp4=True)
    for name, p in layer.named_parameters():
        if name.endswith("_scale"):
            p.random_(121, 124)
        elif p.dtype == torch.uint8:
            p.random_(0, 256)
        else:
            p.normal_()
    pointers = [p.data_ptr() for p in layer.parameters()]
    x = torch.randn(17, _config().hidden_size, dtype=torch.bfloat16)

    def run():
        return layer(x.cuda()).cpu()

    with torch.inference_mode():
        expected = run()
        for _ in range(2):
            gc.collect()
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.empty_cache()
            ordinary = sum(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if s["device"] == torch.cuda.current_device()
                and tuple(s["segment_pool_id"]) == (0, 0)
            )
            assert ordinary == 0
            saver.resume()
            assert pointers == [p.data_ptr() for p in layer.parameters()]
            torch.testing.assert_close(expected, run(), atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="torch_memory_saver.configure_subprocess requires native CUDA preload hooks",
)
def test_mxfp4_release_resume():
    import subprocess
    import sys
    from pathlib import Path

    import torch_memory_saver

    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_ergo_routed_experts import _check_mxfp4_release_resume; _check_mxfp4_release_resume()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )
