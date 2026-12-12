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

"""Block-FP8 and W8A16 dummy operands survive real checkpoint publication."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.moe.types import MoELayerSpec
from tokenspeed.runtime.layers.moe.weights import create_layer_weights
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.w8a16_fp8_block import (
    W8A16Fp8BlockConfig,
    initialize_w8a16_dummy_codes,
    validate_w8a16_weights,
)
from tokenspeed.runtime.model_loader import loader
from tokenspeed.runtime.model_loader.weight_utils import initialize_dummy_weights
from tokenspeed.runtime.utils.env import global_server_args_dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


class _ExpertWeights(nn.Module):
    def __init__(
        self, tp_size, *, tp_rank, hidden_size, intermediate_size, quant_config
    ):
        super().__init__()
        self.quant_config = quant_config
        spec = MoELayerSpec(
            top_k=2,
            num_experts=4,
            num_local_experts=2,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation="swiglu",
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=1,
            ep_size=2,
        )
        create_layer_weights(spec, self, quant_config.get_name(), quant_config)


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
        self.experts = _ExpertWeights(
            tp_size,
            tp_rank=tp_size - 1,
            hidden_size=256,
            intermediate_size=512,
            quant_config=W8A16Fp8BlockConfig(ignored_layers=[]),
        )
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
    monkeypatch.setattr(
        loader, "_initialize_model", lambda model_config, load_config: model
    )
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


def _publish_expert_checkpoint(model, intermediate_size, value):
    hidden_size = model.w2_weight.shape[1]
    block_rows = (intermediate_size + 127) // 128
    block_cols = (hidden_size + 127) // 128
    serialized = model.quant_config.is_checkpoint_fp8_serialized
    for expert in range(model.w2_weight.shape[0]):
        for shard_id, weight, scale, shape, scale_shape in (
            (
                "w1",
                model.w13_weight,
                model.w13_weight_scale_inv,
                (intermediate_size, hidden_size),
                (block_rows, block_cols),
            ),
            (
                "w3",
                model.w13_weight,
                model.w13_weight_scale_inv,
                (intermediate_size, hidden_size),
                (block_rows, block_cols),
            ),
            (
                "w2",
                model.w2_weight,
                model.w2_weight_scale_inv,
                (hidden_size, intermediate_size),
                (block_cols, block_rows),
            ),
        ):
            weight.weight_loader(
                weight,
                torch.full(
                    shape,
                    value,
                    dtype=weight.dtype if serialized else torch.bfloat16,
                    device="cpu",
                ),
                shard_id,
                local_expert_id=expert,
            )
            if serialized:
                scale.weight_loader(
                    scale,
                    torch.ones(scale_shape, dtype=scale.dtype, device="cpu"),
                    shard_id,
                    local_expert_id=expert,
                )


def _expert_output(model, x):
    weights = []
    for codes, scales in (
        (model.w13_weight, model.w13_weight_scale_inv),
        (model.w2_weight, model.w2_weight_scale_inv),
    ):
        validate_w8a16_weights(codes, scales)
        decoded = codes.float() * scales.repeat_interleave(
            128, dim=-2
        ).repeat_interleave(128, dim=-1)
        weights.append(decoded.to(torch.bfloat16))
    gate, up = (x @ weights[0].transpose(-2, -1)).chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up) @ weights[1].transpose(-2, -1)


@pytest.mark.parametrize(
    "quant_kind,serialized,device",
    [
        pytest.param("w8a16_fp8_block", True, "cpu", id="w8a16-cpu"),
        pytest.param("w8a16_fp8_block", True, "cuda", id="w8a16-cuda"),
        pytest.param("fp8", True, "cpu", id="fp8-cpu"),
        pytest.param("fp8", True, "cuda", id="fp8-cuda"),
        pytest.param("fp8", False, "cuda", id="fp8-online-cuda"),
    ],
)
@pytest.mark.parametrize(
    "intermediate_size,padded_size,tp_size",
    [(192, 256, 1), (192, 256, 2), (320, 512, 2), (320, 512, 4)],
)
def test_dummy_to_real_experts_clear_padding(
    monkeypatch, device, intermediate_size, padded_size, tp_size, quant_kind, serialized
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ispp = padded_size // tp_size
    quant_config = (
        W8A16Fp8BlockConfig(ignored_layers=[])
        if quant_kind == "w8a16_fp8_block"
        else Fp8Config(
            is_checkpoint_fp8_serialized=serialized,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
    )
    for rank in range(tp_size):
        with torch.device(device):
            model = _ExpertWeights(
                tp_size,
                tp_rank=rank,
                hidden_size=128,
                intermediate_size=padded_size,
                quant_config=quant_config,
            )
            cold = _ExpertWeights(
                tp_size,
                tp_rank=rank,
                hidden_size=128,
                intermediate_size=padded_size,
                quant_config=quant_config,
            )
        monkeypatch.setattr(
            loader,
            "_initialize_model",
            lambda model_config, load_config, *, model=model: model,
        )
        loader.DummyModelLoader(LoadConfig()).load_model(
            model_config=SimpleNamespace(dtype=torch.bfloat16),
            device_config=SimpleNamespace(device=device),
        )
        pointers = [p.data_ptr() for p in model.parameters()]
        valid = min(ispp, max(0, intermediate_size - rank * ispp))
        x = torch.ones(2, 3, 128, dtype=torch.bfloat16, device=device)
        # Exercise publication through registered checkpoint loaders, including
        # a TP tail and a rank whose entire shard is padding. Repeat the update
        # to cover both zero and nonzero checkpoints after dummy startup.
        for value in (0.0, 0.25):
            _publish_expert_checkpoint(model, intermediate_size, value)
            _publish_expert_checkpoint(cold, intermediate_size, value)
            if quant_kind == "w8a16_fp8_block":
                initialize_dummy_weights(model)
            for actual, expected in zip(
                model.parameters(), cold.parameters(), strict=True
            ):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            for padding in (
                model.w13_weight[:, valid:ispp],
                model.w13_weight[:, ispp + valid :],
                model.w2_weight[:, :, valid:],
            ):
                assert torch.count_nonzero(padding.float()) == 0
            actual = _expert_output(model, x)
            assert torch.equal(actual, _expert_output(cold, x))
            assert torch.isfinite(actual).all()
            if value == 0.0 or valid == 0:
                assert torch.count_nonzero(actual) == 0
            else:
                assert torch.count_nonzero(actual) > 0
            assert pointers == [p.data_ptr() for p in model.parameters()]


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
