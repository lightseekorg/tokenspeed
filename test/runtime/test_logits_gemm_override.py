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

"""Explicit GEMM selection must also govern the unquantized LM head."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.selection import NoKernelFoundError, kernel_override
from transformers import PretrainedConfig

import tokenspeed.runtime.layers.logits_processor as logits_module
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.utils.env import global_server_args_dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")


@pytest.fixture
def projection(monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "logits_gemm_override", None)
    monkeypatch.delenv("TOKENSPEED_KERNEL_OVERRIDE_GEMM_MM", raising=False)
    # Only the accelerator is substituted. Projection, weight owner and kernel
    # selection execute normally on real CPU tensors.
    platform = replace(logits_module.current_platform(), vendor="nvidia")
    monkeypatch.setattr(logits_module, "current_platform", lambda: platform)
    processor = LogitsProcessor(
        PretrainedConfig(vocab_size=8),
        tp_rank=0,
        tp_size=1,
        tp_group=(0,),
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    head = ParallelLMHead(
        8,
        2,
        params_dtype=torch.bfloat16,
        padding_size=1,
        tp_rank=0,
        tp_size=1,
        tp_group=(0,),
    )
    with torch.no_grad():
        head.weight.copy_(torch.arange(16).reshape(8, 2) / 4)
    hidden = torch.tensor([[1, 2], [-1, 0.5]], dtype=torch.float32)
    assert hidden.device.type == head.weight.device.type == "cpu"
    return processor, head, hidden


@pytest.mark.parametrize("fused", [False, True])
def test_lm_head_rejects_an_unknown_explicit_gemm(projection, fused):
    processor, head, hidden = projection
    processor._use_fused_lm_head = fused
    with kernel_override("gemm", "mm", "missing_explicit_logits_gemm"):
        with pytest.raises(NoKernelFoundError, match="Override.*not found"):
            processor._project_logits(hidden, head, None)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_lm_head_preserves_dtype_and_bias_for_an_explicit_gemm(
    projection, fused, has_bias
):
    processor, head, hidden = projection
    processor._use_fused_lm_head = fused
    bias = torch.arange(8, dtype=torch.bfloat16) / 16 if has_bias else None
    with kernel_override("gemm", "mm", "torch_mm"):
        actual = processor._project_logits(hidden, head, bias)
    expected = hidden.to(head.weight.dtype) @ head.weight.T
    if bias is not None:
        expected = expected + bias
    assert actual.dtype == head.weight.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_lm_head_environment_override_takes_precedence(projection, monkeypatch):
    processor, head, hidden = projection
    monkeypatch.setenv("TOKENSPEED_KERNEL_OVERRIDE_GEMM_MM", "torch_mm")
    with kernel_override("gemm", "mm", "missing_explicit_logits_gemm"):
        actual = processor._project_logits(hidden, head, None)
    torch.testing.assert_close(
        actual, hidden.to(head.weight.dtype) @ head.weight.T, rtol=0, atol=0
    )


@pytest.mark.parametrize("fused", [False, True])
def test_lm_head_without_override_keeps_ordinary_projection(projection, fused):
    processor, head, hidden = projection
    processor._use_fused_lm_head = fused
    actual = processor._project_logits(hidden, head, None)
    torch.testing.assert_close(
        actual, hidden.to(head.weight.dtype) @ head.weight.T, rtol=0, atol=0
    )


def _scoped_processor(kernel, monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "logits_gemm_override", kernel)
    return _processor()


def _processor():
    return LogitsProcessor(
        PretrainedConfig(vocab_size=8),
        tp_rank=0,
        tp_size=1,
        tp_group=(0,),
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )


def test_scoped_lm_head_override_is_enforced(projection, monkeypatch):
    _, head, hidden = projection
    processor = _scoped_processor("missing_explicit_logits_gemm", monkeypatch)
    with pytest.raises(NoKernelFoundError, match="Override.*not found"):
        processor._project_logits(hidden, head, None)


@pytest.mark.parametrize("has_bias", [False, True])
def test_scoped_lm_head_preserves_values_without_global_override(
    projection, monkeypatch, has_bias
):
    _, head, hidden = projection
    processor = _scoped_processor("torch_mm", monkeypatch)
    bias = torch.arange(8, dtype=torch.bfloat16) / 16 if has_bias else None
    actual = processor._project_logits(hidden, head, bias)
    expected = hidden.to(head.weight.dtype) @ head.weight.T
    if bias is not None:
        expected = expected + bias
    assert actual.dtype == head.weight.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    from tokenspeed_kernel.selection import resolve_kernel_override

    assert resolve_kernel_override("gemm", "mm", None) is None


def test_scoped_lm_head_rejects_conflicting_global_override(projection, monkeypatch):
    _, head, hidden = projection
    processor = _scoped_processor("torch_mm", monkeypatch)
    with kernel_override("gemm", "mm", "missing_explicit_logits_gemm"):
        with pytest.raises(ValueError, match="conflicts with.*global"):
            processor._project_logits(hidden, head, None)


@pytest.mark.parametrize("kernel", ["", " ", "torch_mm ", 7])
def test_scoped_lm_head_refuses_invalid_selection(projection, monkeypatch, kernel):
    with pytest.raises(ValueError, match="nonempty kernel name"):
        _scoped_processor(kernel, monkeypatch)


def test_scoped_lm_head_cannot_bypass_numerics_envelope(projection, monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    with pytest.raises(ValueError, match="cannot bypass a numerics envelope"):
        _scoped_processor("torch_mm", monkeypatch)


def test_scoped_lm_head_accepts_matching_global_selection(projection, monkeypatch):
    _, head, hidden = projection
    processor = _scoped_processor("torch_mm", monkeypatch)
    with kernel_override("gemm", "mm", "torch_mm"):
        actual = processor._project_logits(hidden, head, None)
    torch.testing.assert_close(
        actual, hidden.to(head.weight.dtype) @ head.weight.T, rtol=0, atol=0
    )


def test_server_setting_reaches_the_actual_lm_head(projection, tmp_path):
    from tokenspeed_kernel.platform import pdl_enabled

    from tokenspeed.runtime.utils.env import global_server_args_dict_update
    from tokenspeed.runtime.utils.server_args import ServerArgs

    _, head, hidden = projection
    before = dict(global_server_args_dict)
    before_pdl = pdl_enabled()
    try:
        from transformers import Qwen3Config

        Qwen3Config(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=64,
            architectures=["Qwen3ForCausalLM"],
        ).save_pretrained(tmp_path)
        import argparse

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        settings = ServerArgs.from_cli_args(
            parser.parse_args(
                [
                    "--model",
                    str(tmp_path),
                    "--logits-gemm-override",
                    "missing_explicit_logits_gemm",
                ]
            )
        )
        global_server_args_dict_update(settings)
        processor = _processor()
        with pytest.raises(NoKernelFoundError, match="Override.*not found"):
            processor._project_logits(hidden, head, None)
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(before)
        pdl_enabled(before_pdl)
