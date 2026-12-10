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

"""The gfx950 Gluon V4.1 in-place RoPE is bit-exact with the Triton kernel."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41_triton
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.rope import (  # noqa: E402
    gluon_dsv41_rope_inplace_gfx950,
    launch_gluon_dsv41_rope_inplace_gfx950,
)

DEVICE = "cuda"


def test_rope_inplace_matches_triton():
    cache = torch.randn(4096, 64, device=DEVICE, dtype=torch.float32)

    def check(shape):
        # Strided rows: the rotated tail sits inside wider rows.
        base = torch.randn(*shape[:-1], shape[-1] + 32, device=DEVICE)
        values = base.to(torch.bfloat16)[..., : shape[-1]]
        positions = torch.randint(-2, 4096, (shape[0],), device=DEVICE)
        weights = torch.randn(shape[0], shape[1], device=DEVICE).to(torch.bfloat16)
        expected, actual = values.clone(), values.clone()
        expected_weights, actual_weights = weights.clone(), weights.clone()
        dsv41_triton.rope_weights_inplace(
            expected, positions, cache, expected_weights, 0.125
        )
        launch_gluon_dsv41_rope_inplace_gfx950(
            actual, positions, cache, actual_weights, 0.125
        )
        assert torch.equal(actual, expected)
        assert torch.equal(actual_weights, expected_weights)

    check((2, 64, 128))
    with assert_no_triton_compile(gluon_dsv41_rope_inplace_gfx950):
        for tokens in (1, 7, 64):
            check((tokens, 64, 128))
    check((3, 8, 512))

    # The common call: [tokens, dim] rows without head weights.
    values = torch.randn(5, 192, device=DEVICE).to(torch.bfloat16)[:, :128]
    positions = torch.randint(-2, 4096, (5,), device=DEVICE)
    expected, actual = values.clone(), values.clone()
    dsv41_triton.rope_inplace(expected, positions, cache)
    launch_gluon_dsv41_rope_inplace_gfx950(actual, positions, cache, None, 1.0)
    assert torch.equal(actual, expected)
