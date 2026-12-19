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
from unittest import mock

import pytest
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
