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

"""Regression test: EAGLE3 ``d2t`` loading follows the weight's device.

The draft vocabulary map is built as ``loaded_weight + torch.arange(n)``.
``torch.arange`` defaults to CPU, which matched every CPU-staging weight
loader. A GPU-direct loader yields ``loaded_weight`` already on the device,
making a CPU arange raise "Expected all tensors to be on the same device".
"""

import os
import sys
from unittest import mock

import pytest
import torch

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.models.deepseek_v3 import (
    DeepseekV3ForCausalLM,
    Eagle3DeepseekV2ForCausalLM,
)
from tokenspeed.runtime.models.llama_eagle3 import LlamaForCausalLMEagle3


@pytest.mark.skipif(
    (not torch.cuda.is_available()), reason=("needs a GPU to place the weight on")
)
class TestEagle3D2TDevice:
    D2T = torch.tensor([5, 7, 9], dtype=torch.long)

    def _assert_hot_token_id(self, model):
        # loaded_weight + arange(3) == [5, 8, 11]
        assert (model.hot_token_id.device.type) == ("cuda")
        assert torch.equal(
            model.hot_token_id.cpu(), torch.tensor([5, 8, 11], dtype=torch.long)
        )

    def test_llama_eagle3_places_hot_token_id_on_the_weight_device(self):
        # A real instance (no base ``__init__``): ``load_weights`` is the
        # session-wrapped class method and reads the session fields off
        # ``self``, which the class-level defaults provide.
        model = object.__new__(LlamaForCausalLMEagle3)
        torch.nn.Module.__init__(model)
        LlamaForCausalLMEagle3.load_weights(model, [("d2t", self.D2T.to("cuda"))])
        self._assert_hot_token_id(model)

    def test_deepseek_eagle3_places_hot_token_id_on_the_weight_device(self):
        # Only the ``d2t`` branch is under test. The instance is built without
        # ``__init__`` so zero-arg ``super()`` still resolves, and the base
        # class -- which consumes the remaining (here empty) list and needs a
        # real module tree -- is stubbed out.
        model = object.__new__(Eagle3DeepseekV2ForCausalLM)
        # The stub drains the stream, as the base class does.
        with mock.patch.object(
            DeepseekV3ForCausalLM,
            "load_weights",
            side_effect=lambda weights: list(weights),
        ):
            Eagle3DeepseekV2ForCausalLM.load_weights(
                model, [("d2t", self.D2T.to("cuda"))]
            )
        self._assert_hot_token_id(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
