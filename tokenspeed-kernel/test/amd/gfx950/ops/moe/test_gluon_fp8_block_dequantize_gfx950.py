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

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the Gluon block-FP8 dequantize tests",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (  # noqa: E402
    gluon_fp8_block_dequantize,
    warp_decode,
)

_BLOCK = 128


def _reference(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``codes * scale`` in FP32 with one scale per 128x128 block, as BF16."""
    rows, columns = weight.shape[-2:]
    expanded = scale.repeat_interleave(_BLOCK, dim=-2)[..., :rows, :]
    expanded = expanded.repeat_interleave(_BLOCK, dim=-1)[..., :columns]
    return (weight.float() * expanded).bfloat16()


def _codes(*shape: int, generator: torch.Generator) -> torch.Tensor:
    # Bytes below 0x7F are finite, non-negative E4M3 values.
    return torch.randint(
        0, 0x7F, shape, device="cuda", dtype=torch.uint8, generator=generator
    ).view(torch.float8_e4m3fn)


# Whole blocks, partial trailing blocks on both axes, and a matrix smaller
# than the kernel's 256-element tile.
@pytest.mark.parametrize(
    "experts, rows, columns",
    [(3, 256, 384), (5, 200, 300), (2, 8, 24), (1, 129, 1)],
)
def test_matches_reference(experts: int, rows: int, columns: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(experts + rows + columns)
    weight = _codes(experts, rows, columns, generator=generator)
    scale = torch.rand(
        (experts, -(-rows // _BLOCK), -(-columns // _BLOCK)),
        device="cuda",
        generator=generator,
    )

    actual = gluon_fp8_block_dequantize(weight, scale)

    assert actual.dtype == torch.bfloat16 and actual.shape == weight.shape
    torch.testing.assert_close(actual, _reference(weight, scale), atol=0, rtol=0)


def test_dequantizes_experts_past_int32_offsets() -> None:
    # 128x128 experts whose last one starts exactly 2**31 elements in. Only
    # the first and last experts hold known codes; the rest stays unwritten.
    rows = columns = _BLOCK
    experts = 2**31 // (rows * columns) + 1
    weight_bytes = experts * rows * columns
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 4 * weight_bytes:
        pytest.skip("needs about 7 GiB of free GPU memory")
    generator = torch.Generator(device="cuda").manual_seed(31)
    weight = torch.empty(
        (experts, rows, columns), device="cuda", dtype=torch.float8_e4m3fn
    )
    ends = [0, experts - 1]
    weight[ends] = _codes(2, rows, columns, generator=generator)
    scale = torch.rand((experts, 1, 1), device="cuda", generator=generator)
    assert (experts - 1) * weight.stride(0) >= 2**31

    actual = gluon_fp8_block_dequantize(weight, scale)

    torch.testing.assert_close(
        actual[ends], _reference(weight[ends], scale[ends]), atol=0, rtol=0
    )


def test_launch_metadata_counts_codes_scales_and_output() -> None:
    weight = torch.empty((3, 200, 300), dtype=torch.float8_e4m3fn)
    scale = torch.empty((3, 2, 3), dtype=torch.float32)

    metadata = warp_decode._block_fp8_dequantize_launch_metadata(
        (3 * 235,),
        SimpleNamespace(name="dequantize"),
        {"weight_ptr": weight, "scale_ptr": scale},
    )

    assert metadata == {"name": "dequantize", "bytes": 3 * 200 * 300 * 3 + 18 * 4}
    kernel = warp_decode._block_fp8_dequantize_kernel
    assert kernel.launch_metadata is warp_decode._block_fp8_dequantize_launch_metadata
