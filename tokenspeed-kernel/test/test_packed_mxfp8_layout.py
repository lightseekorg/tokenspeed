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

import pytest
import torch
from tokenspeed_kernel.ops.attention.prologue import (
    LatentKVCache,
    PackedMXFP8Rows,
    packed_mxfp8_row_bytes,
)
from tokenspeed_kernel.ops.attention.prologue.checks import check_latent_store


@pytest.mark.parametrize(
    "width, row_bytes", [(32, 48), (512, 528), (576, 608), (640, 672)]
)
def test_packed_mxfp8_allocation_matches_store_contract(width, row_bytes):
    assert packed_mxfp8_row_bytes(width) == row_bytes
    latent = torch.zeros(2, width, dtype=torch.bfloat16)
    slots = torch.arange(2, dtype=torch.int64)
    cache = LatentKVCache(
        kv_cache=PackedMXFP8Rows(torch.empty(4, 1, row_bytes, dtype=torch.uint8)),
        slots=slots,
        sanitize=False,
        write_mask=None,
    )
    check_latent_store(latent, cache)
    # Logical channels alone omit both scale bytes and padding.
    undersized = LatentKVCache(
        kv_cache=PackedMXFP8Rows(torch.empty(4, 1, width, dtype=torch.uint8)),
        slots=slots,
        sanitize=False,
        write_mask=None,
    )
    with pytest.raises(ValueError, match="packed MXFP8"):
        check_latent_store(latent, undersized)


@pytest.mark.parametrize("width", [-32, 0, 31, 33, 575])
def test_packed_mxfp8_rejects_incomplete_scale_groups(width):
    with pytest.raises(ValueError, match="positive multiple of 32"):
        packed_mxfp8_row_bytes(width)
