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

"""A KVP decode's value projection after the partials combine.

GLM-5.3's ``w_vc`` (16 heads at TP4, 512 -> 256) projects the combined
latent; with ``o_proj``'s FP8 group outputs and no gate the quantizing
projection writes only them, bit for bit what projecting and then quantizing
gives, and leaves the BF16 output alone; a gated projection writes its output
and quantizes from it.
"""

import os
import sys

import pytest
import torch
from tokenspeed_kernel.ops.attention.mla import mla_project_value
from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_cdna4),
    reason="the token-group FP8 quantizer and its fused projection run on AMD gfx950",
)

HEADS, LATENT, VALUE = 16, 512, 256


def _projection(rows, gated):
    from tokenspeed.runtime.layers.attention.dcp.comm import ValueProjection

    generator = torch.Generator(device="cuda").manual_seed(rows + 7 * gated)
    latent = torch.randn((rows, HEADS, LATENT), device="cuda", generator=generator).to(
        torch.bfloat16
    )
    # The loader's layout: [heads, latent, value] with the latent (reduction)
    # dimension inner, as the fused projection takes it.
    weight = (
        torch.randn((HEADS, VALUE, LATENT), device="cuda", generator=generator) / 16
    ).to(torch.bfloat16)
    weight = weight.transpose(1, 2)
    gate = (
        torch.randn((rows, HEADS * VALUE), device="cuda", generator=generator).to(
            torch.bfloat16
        )
        if gated
        else None
    )
    out = torch.full((rows, HEADS * VALUE), 7.0, device="cuda", dtype=torch.bfloat16)
    projection = ValueProjection(
        weight=weight,
        gate=gate,
        out=out,
        group_weight=None,
        fp8_out=torch.empty(
            (rows, HEADS * VALUE), device="cuda", dtype=torch.float8_e4m3fn
        ),
        fp8_scales_out=torch.empty(
            (rows, HEADS * VALUE // 128), device="cuda", dtype=torch.float32
        ),
    )
    return latent, projection


def _expected(latent, projection):
    out = mla_project_value(latent, projection.weight, gate=projection.gate)
    codes = torch.empty_like(projection.fp8_out)
    scales = torch.empty_like(projection.fp8_scales_out)
    fp8_group_quantize_into(out, codes, scales)
    return out, codes, scales


@pytest.mark.parametrize("rows", [1, 16, 96])
def test_ungated_projection_writes_only_the_fp8_outputs(rows):
    from tokenspeed.runtime.layers.attention.dcp.comm import project_values

    latent, projection = _projection(rows, gated=False)
    _, codes, scales = _expected(latent, projection)
    assert project_values(latent, projection) is projection.out
    assert torch.equal(projection.fp8_out.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(projection.fp8_scales_out, scales)
    assert (projection.out == 7.0).all()


def test_gated_projection_writes_its_output_and_quantizes_it():
    from tokenspeed.runtime.layers.attention.dcp.comm import project_values

    latent, projection = _projection(16, gated=True)
    out, codes, scales = _expected(latent, projection)
    project_values(latent, projection)
    assert torch.equal(projection.out, out)
    assert torch.equal(projection.fp8_out.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(projection.fp8_scales_out, scales)
