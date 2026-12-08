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


"""Ascend V4.1 router arithmetic and selection-only bias."""

import json
import os
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("deep_gemm")
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.platform import current_platform


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("rows", [0, 1, 37, 512])
def test_mega_gate_matches_score_routing(rows):
    gen = torch.Generator(device="cpu").manual_seed(124)
    x = torch.randn(rows, 5120, generator=gen).bfloat16()
    w = (torch.randn(384, 5120, generator=gen) * 0.013).bfloat16()
    bias = torch.linspace(-0.3, 0.3, 384)
    scores = torch.nn.functional.softplus(x.float() @ w.float().T).sqrt()
    ids = (scores + bias).topk(6).indices
    expected = scores.gather(1, ids)
    expected = expected / expected.sum(1, keepdim=True) * 1.5
    xp, wp = x.npu(), w.npu()
    actual, indices = moe_topk(
        None,
        6,
        "sqrt_softplus",
        "topk",
        True,
        1.5,
        correction_bias=bias.npu(),
        hidden_states=xp,
        gate_weight=wp,
        override="ascend_bf16_mega_gate",
    )
    expected_ids, order = ids.sort(dim=-1)
    actual_ids, actual_order = indices.cpu().long().sort(dim=-1)
    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(
        actual.cpu().gather(1, actual_order),
        expected.gather(1, order),
        atol=2e-5,
        rtol=2e-5,
    )
    logits = dsv4_linear_fp32(xp, wp, override="ascend_deepgemm_bf16_linear_fp32")
    torch.testing.assert_close(
        logits.cpu(), x.float() @ w.float().T, rtol=3e-5, atol=2e-5
    )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_mega_gate_with_checkpoint_router():
    model_dir = os.environ.get("DEEPINFER_HF_MODEL_DIR")
    if not model_dir:
        pytest.skip("V4.1 checkpoint path not supplied")
    from safetensors import safe_open

    model = Path(model_dir)
    cfg = json.loads((model / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    files = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(name):
        name = f"layers.0.ffn.gate.{name}"
        with safe_open(model / files[name], framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)

    weight, bias = read("weight"), read("bias").float()
    x = torch.randn(
        128, weight.shape[1], generator=torch.Generator().manual_seed(41)
    ).bfloat16()
    scores = torch.nn.functional.softplus(x.float() @ weight.float().T).sqrt()
    k, factor = cfg["num_experts_per_tok"], cfg["routed_scaling_factor"]
    ids = (scores + bias).topk(k).indices.sort(dim=1).values
    expected = scores.gather(1, ids)
    expected = expected / expected.sum(dim=1, keepdim=True) * factor
    actual, indices = moe_topk(
        None,
        k,
        "sqrt_softplus",
        "topk",
        True,
        factor,
        correction_bias=bias.npu(),
        hidden_states=x.npu(),
        gate_weight=weight.npu(),
        override="ascend_bf16_mega_gate",
    )
    actual_ids, order = indices.cpu().long().sort(dim=1)
    torch.testing.assert_close(actual_ids, ids)
    torch.testing.assert_close(
        actual.cpu().gather(1, order), expected, rtol=2e-5, atol=2e-5
    )
