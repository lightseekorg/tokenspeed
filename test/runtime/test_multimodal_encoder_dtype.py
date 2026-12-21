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

from types import SimpleNamespace

import torch

from tokenspeed.runtime.execution.model_runner import infer_multimodal_encoder_dtype


class _VisionTower(torch.nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(1, dtype=dtype))

    @property
    def dtype(self) -> torch.dtype:
        return self.weight.dtype


def test_infers_direct_visual_dtype():
    model = SimpleNamespace(visual=_VisionTower(torch.bfloat16))

    assert infer_multimodal_encoder_dtype(model) == "bfloat16"


def test_infers_nested_vision_tower_dtype():
    model = SimpleNamespace(
        model=SimpleNamespace(vision_tower=_VisionTower(torch.float16))
    )

    assert infer_multimodal_encoder_dtype(model) == "float16"


def test_returns_none_without_vision_tower():
    assert infer_multimodal_encoder_dtype(SimpleNamespace()) is None
