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

"""The Qwen3.5 decode monokernel seam: which layer classes the switch builds.
CPU only."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs.qwen3_5_config import Qwen3_5TextConfig  # noqa: E402
from tokenspeed.runtime.models.qwen3_5 import (  # noqa: E402
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5LinearDecoderLayer,
    Qwen3_5MonokernelAttentionDecoderLayer,
    Qwen3_5MonokernelLinearDecoderLayer,
)
from tokenspeed.runtime.models.qwen3_5_monokernel import (  # noqa: E402
    NOT_BF16_KV,
    kv_reasons,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402
from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    decode_monokernel_refusal,
)


@pytest.mark.parametrize("switch", [False, True])
def test_the_switch_builds_the_monokernel_layer_classes(switch) -> None:
    """With --decode-monokernel, the dense model builds each layer from its
    monokernel class; without it, from the regular class."""
    model = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = Qwen3_5TextConfig(decode_monokernel=switch)
    built = {
        layer_type: model.decoder_layer_cls(layer_type)
        for layer_type in ("attention", "linear_attention")
    }
    if switch:
        assert built == {
            "attention": Qwen3_5MonokernelAttentionDecoderLayer,
            "linear_attention": Qwen3_5MonokernelLinearDecoderLayer,
        }
    else:
        assert built == {
            "attention": Qwen3_5AttentionDecoderLayer,
            "linear_attention": Qwen3_5LinearDecoderLayer,
        }


def test_the_switch_serves_the_dense_model_only() -> None:
    assert decode_monokernel_refusal(["Qwen3_5ForConditionalGeneration"]) is None
    refusal = decode_monokernel_refusal(["Qwen3_5MoeForConditionalGeneration"])
    assert refusal is not None and "Qwen3_5MoeForConditionalGeneration" in refusal


@pytest.mark.parametrize(
    "kv_cache_dtype, reasons",
    [("auto", []), ("bf16", []), ("fp8_e4m3", [NOT_BF16_KV]), ("mxfp8", [NOT_BF16_KV])],
)
def test_only_a_bf16_kv_cache_takes_the_attention_kernel(
    monkeypatch, kv_cache_dtype, reasons
) -> None:
    """Another cache dtype fails at startup, not at the first decode step."""
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", kv_cache_dtype)
    assert kv_reasons() == reasons
