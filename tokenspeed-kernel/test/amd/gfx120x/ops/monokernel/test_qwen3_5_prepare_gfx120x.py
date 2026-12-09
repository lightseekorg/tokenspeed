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

"""The Qwen3.5 dense monokernel prepare ops on gfx120x."""

from __future__ import annotations

import pytest
import torch
from utils import is_rdna4

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.model.qwen3_5.monokernel import (  # noqa: E402
    prepare_qwen3_5_delta_layer,
)
from tokenspeed_kernel_amd.ops.gfx120x.monokernel.qwen3_5 import layer  # noqa: E402

H, I, P, HV = 5120, 17408, 16480, 48


def _empty_mxfp4(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A zero ``[n, k]`` MXFP4 weight in checkpoint order."""
    return (
        torch.zeros((n, k // 2), dtype=torch.uint8),
        torch.zeros((n, k // 32), dtype=torch.uint8),
    )


@pytest.mark.parametrize("hidden", [H, 4096])
def test_prepare_serves_only_the_shapes_the_kernels_are_compiled_for(hidden) -> None:
    """A dense layer of another width has no monokernel: its launch would
    read the weights with the compiled sizes."""
    intermediate = I if hidden == H else 12288
    tensors = {
        "input_norm": torch.zeros(hidden, dtype=torch.bfloat16),
        "post_attention_norm": torch.zeros(hidden, dtype=torch.bfloat16),
        "in_proj_qkvzba": _empty_mxfp4(P, hidden),
        "out_proj": _empty_mxfp4(hidden, 6144),
        "gate_up_proj": _empty_mxfp4(2 * intermediate, hidden),
        "down_proj": _empty_mxfp4(hidden, intermediate),
        "conv_w": torch.zeros((10240, 4), dtype=torch.bfloat16),
        "a_log": torch.zeros(HV),
        "dt_bias": torch.zeros(HV),
        "norm_w": torch.zeros(128, dtype=torch.bfloat16),
    }
    fused = prepare_qwen3_5_delta_layer(max_rows=layer.MAX_ROWS, tensors=tensors)
    assert (fused is not None) == (hidden == H)
