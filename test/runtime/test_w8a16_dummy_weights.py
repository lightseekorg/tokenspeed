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

"""W8A16 dummy operands survive loader processing and checkpoint replacement."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.moe.types import MoELayerSpec
from tokenspeed.runtime.layers.moe.weights import create_layer_weights
from tokenspeed.runtime.layers.quantization.w8a16_fp8_block import (
    W8A16Fp8BlockConfig,
    initialize_w8a16_dummy_codes,
    validate_w8a16_weights,
)
from tokenspeed.runtime.model_loader import loader
from tokenspeed.runtime.model_loader.weight_utils import initialize_dummy_weights
from tokenspeed.runtime.utils.env import global_server_args_dict


class _ExpertWeights(nn.Module):
    def __init__(self, tp_size):
        super().__init__()
        self.quant_config = W8A16Fp8BlockConfig(ignored_layers=[])
        spec = MoELayerSpec(
            top_k=2,
            num_experts=4,
            num_local_experts=2,
            hidden_size=256,
            intermediate_size=512,
            activation="swiglu",
            tp_rank=tp_size - 1,
            tp_size=tp_size,
            ep_rank=1,
            ep_size=2,
        )
        create_layer_weights(spec, self, "w8a16_fp8_block", self.quant_config)


class _Model(nn.Module):
    def __init__(self, tp_size):
        super().__init__()
        self.linear = ReplicatedLinear(
            256,
            256,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=W8A16Fp8BlockConfig(ignored_layers=[]),
        )
        self.experts = _ExpertWeights(tp_size)
        self.before_processing = None

    def pairs(self):
        return [
            (self.linear.weight, self.linear.weight_scale_inv),
            (self.experts.w13_weight, self.experts.w13_weight_scale_inv),
            (self.experts.w2_weight, self.experts.w2_weight_scale_inv),
        ]

    def post_load_weights(self):
        for codes, scales in self.pairs():
            validate_w8a16_weights(codes, scales)
        self.before_processing = {
            name: p.detach().view(torch.uint8).clone()
            for name, p in self.named_parameters()
        }


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_dummy_loader_initializes_dense_and_expert_storage(
    monkeypatch, device, tp_size
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    with torch.device(device):
        model = _Model(tp_size)
    pointers = [p.data_ptr() for p in model.parameters()]
    monkeypatch.setattr(loader, "_initialize_model", lambda *args: model)
    loaded = loader.DummyModelLoader(LoadConfig()).load_model(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        device_config=SimpleNamespace(device=device),
    )
    assert loaded is model
    assert pointers == [p.data_ptr() for p in model.parameters()]
    for name, p in model.named_parameters():
        assert torch.equal(p.view(torch.uint8), model.before_processing[name])
    for codes, scales in model.pairs():
        values = codes.float()
        assert torch.isfinite(values).all()
        assert values.abs().max() <= 1
        assert (values != 0).float().mean() > 0.9
        assert torch.all(scales == 1e-3)
    x = torch.ones(3, 256, dtype=torch.bfloat16, device=device)
    if device == "cuda":
        assert torch.isfinite(model.linear(x)[0]).all()

    # Loading real operands must replace the dummy values without replacing
    # their owners; a later generic fill must not undo the publication.
    with torch.no_grad():
        checkpoint = {
            name: torch.full_like(p, 0.25 if p.dtype == torch.float8_e4m3fn else 0.5)
            for name, p in model.named_parameters()
        }
        model.load_state_dict(checkpoint)
    model.post_load_weights()
    model.linear.quant_method.process_weights_after_loading(model.linear)
    initialize_dummy_weights(model)
    for name, p in model.named_parameters():
        assert torch.equal(p.view(torch.uint8), checkpoint[name].view(torch.uint8))
    assert pointers == [p.data_ptr() for p in model.parameters()]
    expected = torch.full((3, 256), 32.0, device=device, dtype=torch.bfloat16)
    if device == "cuda":
        assert torch.equal(model.linear(x)[0], expected)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_dummy_hooks_do_not_repair_invalid_checkpoint_scales(monkeypatch, value):
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    model = _Model(1)
    with torch.no_grad():
        model.linear.weight_scale_inv.fill_(value)
    initialize_dummy_weights(model)
    with pytest.raises(ValueError, match="finite and positive"):
        model.linear.quant_method.process_weights_after_loading(model.linear)


def test_dummy_codes_fill_large_tensor_tail_reproducibly():
    shape = (1025, 1024)  # More than one staging chunk, with a partial final chunk.
    first = nn.Parameter(
        torch.empty(shape, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    second = nn.Parameter(torch.empty_like(first), requires_grad=False)
    initialize_w8a16_dummy_codes(first, torch.Generator().manual_seed(71))
    initialize_w8a16_dummy_codes(second, torch.Generator().manual_seed(71))
    assert torch.equal(first.view(torch.uint8), second.view(torch.uint8))
    assert torch.isfinite(first.float()).all()
    assert first.float().abs().max() <= 1
    assert (first[-1].float() != 0).float().mean() > 0.9
    initialize_w8a16_dummy_codes(second, torch.Generator().manual_seed(72))
    assert not torch.equal(first.view(torch.uint8), second.view(torch.uint8))
