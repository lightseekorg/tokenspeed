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

"""Serialized W8A16 weights remain the only persistent model weights."""

import pytest
import torch
from tokenspeed_kernel.ops.gemm.w8a16 import plan_w8a16_fp8_block_mm
from tokenspeed_kernel.selection import NoKernelFoundError

from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.quantization.w8a16_fp8_block import W8A16Fp8BlockConfig
from tokenspeed.runtime.utils.env import global_server_args_dict


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
def test_linear_preserves_storage_across_updates(monkeypatch, numerics):
    monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
    # A device without an invariant fused or composite plan rejects this envelope.
    requires_unavailable_plan = False
    if numerics == "rl-bitwise":
        try:
            plan_w8a16_fp8_block_mm(
                input_size=256, output_size=256, batch_invariant=True
            )
        except NoKernelFoundError:
            requires_unavailable_plan = True
    with torch.device("cuda"):
        if requires_unavailable_plan:
            with pytest.raises(NoKernelFoundError, match="batch_invariant"):
                ReplicatedLinear(
                    256,
                    256,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=W8A16Fp8BlockConfig(ignored_layers=[]),
                    prefix="ffn",
                )
            return
        layer = ReplicatedLinear(
            256,
            256,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=W8A16Fp8BlockConfig(ignored_layers=[]),
            prefix="ffn",
        )
        x = torch.randn(7, 256, dtype=torch.bfloat16)
    addresses = [p.data_ptr() for p in layer.parameters()]
    for version in range(3):
        q = (torch.randn((256, 256), device="cuda") * (version + 1)).to(
            torch.float8_e4m3fn
        )
        s = torch.rand((2, 2), device="cuda") * 0.1 + 0.01
        layer.weight.data.copy_(q)
        layer.weight_scale_inv.data.copy_(s)
        layer.quant_method.process_weights_after_loading(layer)
        expected_weight = (
            q.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)
        ).bfloat16()
        from tokenspeed_kernel.ops.gemm import mm

        actual, _ = layer(x)
        plan = layer.quant_method.kernel_plan
        if plan.mode == "mm":
            expected = mm(x, expected_weight, plan=plan)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        else:
            # Fused providers may use a different reduction order from dense GEMM.
            expected = torch.mm(x.float(), expected_weight.float().T).bfloat16()
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        if numerics == "rl-bitwise":
            single, _ = layer(x[:1])
            assert torch.equal(single.view(torch.int16), actual[:1].view(torch.int16))
        assert [p.data_ptr() for p in layer.parameters()] == addresses
        assert all(p.dtype != torch.bfloat16 for p in layer.parameters())
        assert torch.equal(layer.weight.view(torch.uint8), q.view(torch.uint8))
    layer.weight_scale_inv.data.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite and positive"):
        layer.quant_method.process_weights_after_loading(layer)


def test_online_w8a16_requires_model_support_and_preserves_checkpoint_metadata():
    from dataclasses import replace

    from transformers import PretrainedConfig

    from tokenspeed.runtime.configs.load_config import LoadConfig
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.configs.model_profile import ModelProfile
    from tokenspeed.runtime.model_loader.weight_utils import get_quant_config

    class OnlineConfig(W8A16Fp8BlockConfig):
        serialized_source = False

    # Exercise the loader without initializing attention or distributed workers.
    model = ModelConfig.__new__(ModelConfig)
    model.quantization = "w8a16_fp8_block"
    model.hf_config = PretrainedConfig()
    model.model_profile = None
    with pytest.raises(ValueError, match="supports online W8A16"):
        get_quant_config(model, LoadConfig())

    profile = ModelProfile(
        configure_attention=lambda config, args: None,
        cache_family=None,
        linear_attention=None,
        default_attention_backend=None,
        request_token_history=False,
        is_multimodal=False,
        tokenizer_kwargs={},
        attention_instances_per_layer=1,
        numerics_envelopes=frozenset({"auto"}),
        create_attention_config=None,
    )
    model.model_profile = profile
    with pytest.raises(ValueError, match="supports online W8A16"):
        get_quant_config(model, LoadConfig())
    model.model_profile = replace(
        profile,
        create_online_w8a16_config=lambda: W8A16Fp8BlockConfig(ignored_layers=[]),
    )
    with pytest.raises(ValueError, match="Expected an online W8A16"):
        get_quant_config(model, LoadConfig())

    model.model_profile = replace(
        profile,
        create_online_w8a16_config=lambda: OnlineConfig(ignored_layers=["lm_head"]),
    )
    config = get_quant_config(model, LoadConfig())
    assert not config.is_checkpoint_fp8_serialized
    assert config.ignored_layers == ["lm_head"]
    assert config.weight_block_size == [128, 128]
    with pytest.raises(ValueError, match="model-provided linear method"):
        config.get_quant_method(torch.nn.Identity(), "proj")

    model.hf_config.quantization_config = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    }
    assert get_quant_config(model, LoadConfig()).is_checkpoint_fp8_serialized
    model.hf_config.quantization_config["weight_block_size"] = [64, 128]
    with pytest.raises(ValueError, match="128x128"):
        get_quant_config(model, LoadConfig())


def test_checkpoint_interpretation_requires_explicit_weight_only_mode():
    config = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["lm_head"],
    }
    assert W8A16Fp8BlockConfig.override_quantization_method(config, None) is None
    assert (
        W8A16Fp8BlockConfig.override_quantization_method(config, "w8a16_fp8_block")
        == "w8a16_fp8_block"
    )
    assert W8A16Fp8BlockConfig.from_config(config).ignored_layers == ["lm_head"]
    with pytest.raises(ValueError, match="128x128"):
        W8A16Fp8BlockConfig.from_config(config | {"weight_block_size": [64, 128]})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dense_tp_down_projection_loads_full_k_block_weights(monkeypatch):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.deepseek_v3 import DeepseekV3MLP

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    mapping = Mapping(rank=2, world_size=4, attn_tp_size=1, dense_tp_size=4)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            mlp = DeepseekV3MLP(
                1024,
                512,
                "silu",
                mapping,
                W8A16Fp8BlockConfig(ignored_layers=[]),
                "mlp",
                False,
                batch_invariant=True,
            )
    finally:
        torch.set_default_dtype(previous)
    layer = mlp.down_proj
    codes = torch.randn(1024, 512, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand(8, 4, device="cuda") * 0.1 + 0.01
    layer.weight.weight_loader(layer.weight, codes)
    layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scales)
    layer.quant_method.process_weights_after_loading(layer)
    x = torch.randn(7, 512, device="cuda", dtype=torch.bfloat16)
    weight = (
        codes.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
    ).bfloat16()
    expected = (x.float() @ weight[512:768].float().T).bfloat16()
    actual, _ = layer(x)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_launch_parser_accepts_weight_only_block_mode():
    import argparse

    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        ["--model", "/checkpoint", "--quantization", "w8a16_fp8_block"]
    )
    assert args.quantization == "w8a16_fp8_block"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w8a16_partial_blocks_keep_composite_projection_and_bias():
    from tokenspeed_kernel.ops.gemm import mm, plan_dense_gemm
    from tokenspeed_kernel.ops.gemm.w8a16 import (
        w8a16_fp8_block_mm,
    )

    # Exercise composite behavior independently of registered fused providers.
    # Partial blocks, non-contiguous input rows and an empty batch stay valid.
    with torch.device("cuda"):
        codes = torch.randn(129, 257).to(torch.float8_e4m3fn)
        scales = torch.rand(2, 3, dtype=torch.float32) * 0.1 + 0.01
        x = torch.randn(5, 514, dtype=torch.bfloat16)[:, ::2]
        bias = torch.randn(129, dtype=torch.bfloat16)
    plan = plan_dense_gemm(
        mode="mm",
        input_size=257,
        output_size=129,
        dtype=torch.bfloat16,
        batch_size=None,
        batch_invariant=False,
    )
    weight = (
        codes.float()
        * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[:129, :257]
    ).bfloat16()
    actual = w8a16_fp8_block_mm(x, codes, scales, bias=bias, plan=plan)
    expected = mm(x, weight, bias=bias, plan=plan)
    assert torch.equal(actual, expected)
    assert w8a16_fp8_block_mm(x[:0], codes, scales, bias=bias, plan=plan).shape == (
        0,
        129,
    )
    with pytest.raises(ValueError, match="matching FP32"):
        w8a16_fp8_block_mm(x, codes, scales[:, :1], bias=bias, plan=plan)
    with pytest.raises(ValueError, match="bias"):
        w8a16_fp8_block_mm(x, codes, scales, bias=bias[:1], plan=plan)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w8a16_explicit_unavailable_kernel_is_not_replaced():
    from tokenspeed_kernel.ops.gemm.w8a16 import plan_w8a16_fp8_block_mm
    from tokenspeed_kernel.selection import kernel_override

    with kernel_override("gemm", "w8a16_fp8_block_mm", "missing_w8a16_test_kernel"):
        with pytest.raises(NoKernelFoundError):
            plan_w8a16_fp8_block_mm(
                input_size=256, output_size=256, batch_invariant=False
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("offset_input", [None, "codes", "scales", "all"])
def test_weight_loading_validates_alignment_for_selected_plan(
    monkeypatch, fused, offset_input
):
    from tokenspeed_kernel.ops.gemm import plan_dense_gemm
    from tokenspeed_kernel.registry import KernelRegistry, KernelSpec
    from tokenspeed_kernel.selection import kernel_override
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")

    def reference_projection(x, codes, scales, out):
        weight = (
            codes.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        ).bfloat16()
        out.copy_((x.float() @ weight.float().T).bfloat16())

    # Bind a real reference provider without requiring an optional fused library.
    registry = KernelRegistry.get()
    snapshot = registry.snapshot()
    try:
        registry.register(
            KernelSpec(
                name="reference_w8a16_load_alignment",
                family="gemm",
                mode="w8a16_fp8_block_mm",
                solution="reference",
                format_signatures=frozenset(
                    {
                        format_signature(
                            a=dense_tensor_format(torch.bfloat16),
                            b=dense_tensor_format(torch.float8_e4m3fn),
                            scales=dense_tensor_format(torch.float32),
                        )
                    }
                ),
            ),
            reference_projection,
        )
        with torch.device("cuda"), kernel_override(
            "gemm", "w8a16_fp8_block_mm", "reference_w8a16_load_alignment"
        ):
            layer = ReplicatedLinear(
                256,
                256,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=W8A16Fp8BlockConfig(ignored_layers=[]),
                prefix="ffn",
            )
    finally:
        registry.restore(snapshot)
    if not fused:
        # Explicitly cover the composite even when a fused provider is installed.
        layer.quant_method.kernel_plan = plan_dense_gemm(
            mode="mm",
            input_size=256,
            output_size=256,
            dtype=torch.bfloat16,
            batch_size=None,
            batch_invariant=False,
        )
    layer.weight.data.copy_(
        torch.randn(256, 256, device="cuda").to(torch.float8_e4m3fn)
    )
    layer.weight_scale_inv.data.fill_(0.125)
    for name, tensor in (("codes", layer.weight), ("scales", layer.weight_scale_inv)):
        if offset_input in (name, "all"):
            storage = tensor.new_empty(tensor.numel() + 1)
            view = storage[1:].view(tensor.shape)
            view.copy_(tensor)
            tensor.data = view
            assert tensor.is_contiguous() and tensor.data_ptr() % 16 != 0
    addresses = [p.data_ptr() for p in layer.parameters()]
    if fused and offset_input is not None:
        # Loading must fail before the first forward, without replacing storage.
        operand = "codes" if offset_input == "all" else offset_input
        with pytest.raises(ValueError, match=f"16-byte-aligned {operand}"):
            layer.quant_method.process_weights_after_loading(layer)
    else:
        layer.quant_method.process_weights_after_loading(layer)
        x = torch.randn(3, 256, dtype=torch.bfloat16, device="cuda")
        weight = (layer.weight.float() * 0.125).bfloat16()
        expected = (x.float() @ weight.float().T).bfloat16()
        actual, _ = layer(x)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    assert [p.data_ptr() for p in layer.parameters()] == addresses
