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

"""The DSA backend's value projection routes without the projected decode
(a KVP combine, the DCP records) fill a ``ValueProjection``'s FP8 group
outputs as the projected decode's own launch does."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("the value projection runs on a GPU", allow_module_level=True)

from tokenspeed_kernel.ops.attention.mla import mla_project_value  # noqa: E402
from tokenspeed_kernel.ops.quantization.triton import (  # noqa: E402
    _fp8_token_group_quantize_kernel,
)

from tokenspeed.runtime.layers.attention.backends.paged import (  # noqa: E402
    dsa as dsa_backend,
)
from tokenspeed.runtime.layers.attention.dcp.comm import (  # noqa: E402
    ValueProjection,
)

_HEADS = 8
_RANK = 512
_VALUE = 256


def _projection_inputs(tokens: int):
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    latent = torch.randn(
        (tokens, _HEADS * _RANK), device="cuda", generator=generator
    ).to(torch.bfloat16)
    # GLM's absorbed w_vc: the K-major view of a [heads, value, rank] weight.
    weight = torch.randn((_HEADS, _VALUE, _RANK), device="cuda", generator=generator)
    weight = (weight * 0.05).to(torch.bfloat16).transpose(1, 2)
    gate = torch.randn(
        (tokens, _HEADS * _VALUE), device="cuda", generator=generator
    ).to(torch.bfloat16)
    return latent, weight, gate


def _quantize_reciprocal(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The standalone token-group quantizer in its reciprocal form."""
    rows, width = values.shape
    codes = torch.empty_like(values, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, width // 128), device="cuda", dtype=torch.float32)
    groups = rows * (width // 128)
    _fp8_token_group_quantize_kernel[(groups,)](
        values,
        codes,
        scales,
        groups,
        128,
        1e-10,
        -448.0,
        448.0,
        BLOCK=128,
        GROUPS_PER_PROGRAM=1,
        USE_RECIPROCAL=True,
        num_warps=1,
    )
    return codes, scales


@pytest.mark.parametrize("tokens", (1, 6, 40))
def test_unfused_value_projection_fills_its_fp8_groups(tokens: int) -> None:
    latent, weight, gate = _projection_inputs(tokens)
    out = torch.empty((tokens, _HEADS * _VALUE), device="cuda", dtype=torch.bfloat16)
    codes = torch.empty(out.shape, device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.full((tokens, _HEADS * _VALUE // 128), float("nan"), device="cuda")
    projection = ValueProjection(
        weight=weight,
        gate=gate,
        out=out,
        group_weight=None,
        fp8_out=codes,
        fp8_scales_out=scales,
    )

    projected = dsa_backend._projected(latent, _HEADS, projection)

    assert projected.data_ptr() == out.data_ptr()
    expected = mla_project_value(latent.view(tokens, _HEADS, _RANK), weight, gate=gate)
    assert torch.equal(out, expected)
    expected_codes, expected_scales = _quantize_reciprocal(out)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


def test_value_projection_takes_fp8_codes_and_scales_together() -> None:
    latent, weight, gate = _projection_inputs(2)
    out = torch.empty((2, _HEADS * _VALUE), device="cuda", dtype=torch.bfloat16)
    codes = torch.empty(out.shape, device="cuda", dtype=torch.float8_e4m3fn)
    projection = ValueProjection(
        weight=weight, gate=gate, out=out, group_weight=None, fp8_out=codes
    )
    with pytest.raises(ValueError, match="together"):
        dsa_backend._projected(latent, _HEADS, projection)
