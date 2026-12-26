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

"""gfx950 E4M3 output of the V4.1 history gather (``cache_gather``), the
FP8 prefill workspace's rows. It must equal the BF16 gather rounded by
torch (clamp to +-448, round to nearest even) bit for bit.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41

pytest.importorskip("tokenspeed_triton")

from utils import is_cdna4  # noqa: E402

E4M3_MAX = 448.0
needs_gfx950 = pytest.mark.skipif(
    not is_cdna4() or not torch.cuda.is_available(), reason="gfx950 E4M3 conversion"
)


@needs_gfx950
@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("rows", [1, 64, 1000, 4097])
def test_cache_gather_e4m3_equals_rounded_bf16_gather(rows: int, aligned: bool) -> None:
    """The global history gather into an E4M3 workspace is the BF16 gather
    rounded by torch (the products of E2M1 values and E4M3 scales are exact in
    BF16, so there is one rounding either way). An output that is not 4-byte
    aligned takes the byte-wise kernel instead of the vectorized one."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(rows)
    pages = (rows + 63) // 64 + 2
    cache = torch.zeros((pages, 64, 288), dtype=torch.uint8, device=device)
    # values up to 2**9 in magnitude, so the saturation at 448 is exercised
    values = torch.randn((pages * 64, 512), device=device, generator=g) * 2.0 ** (
        torch.randint(-12, 10, (pages * 64, 1), device=device, generator=g).float()
    )
    dsv41.cache_scatter(
        values.to(torch.bfloat16),
        cache,
        torch.arange(pages * 64, device=device),
        "global",
    )
    slots = torch.randperm(pages * 64, device=device, generator=g)[:rows]
    slots[::7] = -1
    bf16 = dsv41.cache_gather(cache, slots, "global", None)
    storage = torch.empty(rows * 512 + 4, dtype=torch.uint8, device=device)
    offset = 0 if aligned else 1
    out = storage[offset : offset + rows * 512].view(torch.float8_e4m3fn)
    fp8 = dsv41.cache_gather(cache, slots, "global", out.view(rows, 512))
    expected = bf16.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    assert torch.equal(fp8.view(torch.uint8), expected.view(torch.uint8))
