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

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.attention import attn_merge_state

from tokenspeed.runtime.models import deepseek_v3
from tokenspeed.runtime.models.deepseek_v3 import DeepseekV3ForCausalLM


class TestDeepseekV3Loader:
    def test_cached_prefix_merge_uses_attention_dispatcher(self):
        assert (deepseek_v3.attn_merge_state) is (attn_merge_state)
        assert not (hasattr(deepseek_v3, "merge_state"))

    def test_missing_checkpoint_scale_params_are_silent(self):
        model = object.__new__(DeepseekV3ForCausalLM)

        with mock.patch("tokenspeed.runtime.models.deepseek_v3.logger") as logger:
            assert (
                model.get_param(
                    {},
                    "model.layers.2.self_attn.k_proj.k_scale",
                )
            ) is None
            assert (
                model.get_param(
                    {},
                    "model.layers.2.self_attn.v_proj.v_scale",
                )
            ) is None

        logger.warning.assert_not_called()

    def test_missing_regular_params_still_warn(self):
        model = object.__new__(DeepseekV3ForCausalLM)

        with mock.patch("tokenspeed.runtime.models.deepseek_v3.logger") as logger:
            assert (
                model.get_param({}, "model.layers.2.self_attn.q_proj.weight")
            ) is None

        logger.warning.assert_called_once()

    @pytest.mark.parametrize("is_amd", [True, False])
    @pytest.mark.parametrize("float32_logits", [True, False])
    def test_router_logit_dtype_follows_the_argument(self, is_amd, float32_logits):
        config = SimpleNamespace(
            n_routed_experts=4,
            hidden_size=8,
            topk_method="noaux_tc",
            moe_router_dtype="float32",
        )
        gate = deepseek_v3.MoEGate(config, float32_logits=float32_logits)
        gate.use_dsv3_router_gemm = False
        hidden = torch.randn(3, 8, dtype=torch.bfloat16)
        gate.weight.data = torch.randn(4, 8).to(torch.bfloat16)

        def matmul(a, b, *, out_dtype=None):
            return (a.float() @ b.float().T).to(out_dtype or a.dtype)

        with (
            mock.patch.object(deepseek_v3, "_platform", SimpleNamespace(is_amd=is_amd)),
            mock.patch.object(deepseek_v3, "mm", side_effect=matmul) as mm,
        ):
            logits = gate(hidden)
        expected = torch.float32 if float32_logits else torch.bfloat16
        assert logits.dtype is expected
        if is_amd:
            # Other models keep the BF16 gate GEMM.
            assert mm.call_args.kwargs.get("out_dtype") is (
                torch.float32 if float32_logits else None
            )
        else:
            mm.assert_not_called()
        if float32_logits:
            reference = hidden.float() @ gate.weight.float().T
            torch.testing.assert_close(logits, reference)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_float32_router_gemm_does_not_round_to_bf16(self):
        config = SimpleNamespace(
            n_routed_experts=256,
            hidden_size=6144,
            topk_method="noaux_tc",
        )
        gate = deepseek_v3.MoEGate(config, float32_logits=True).cuda()
        gate.weight.data = torch.randn(256, 6144, device="cuda").to(torch.bfloat16)
        hidden = torch.randn(16, 6144, device="cuda").to(torch.bfloat16)
        logits = gate(hidden)
        reference = hidden.double() @ gate.weight.double().T
        error = (logits.double() - reference).abs().max() / reference.abs().max()
        widened = (logits.to(torch.bfloat16).double() - reference).abs().max()
        # BF16 output widened to FP32 is off by about 2^-9 relative; FP32 output is not.
        assert error < 1e-5
        assert widened / reference.abs().max() > 1e-4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
