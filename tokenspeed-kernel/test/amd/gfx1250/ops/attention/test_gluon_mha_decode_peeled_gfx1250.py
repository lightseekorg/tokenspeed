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

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for gfx1250 Gluon MHA tests", allow_module_level=True
    )

from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.decode import (  # noqa: E402
    get_config,
    launch_gluon_mha_decode_gfx1250,
)

_PAGE_SIZE = 64
_SEQLEN = 4096


@pytest.mark.parametrize(
    "batch,stage", [(8, "full-gqa-peeled"), (64, "full-gqa-peeled-direct")]
)
def test_peeled_decode_repeats_bit_for_bit(batch: int, stage: str) -> None:
    """The peeled loop reads each K and V tile after that tile's load, so
    every launch on the same inputs returns the same bits."""
    generator = torch.Generator(device="cuda").manual_seed(20261216)
    pages = _SEQLEN // _PAGE_SIZE
    q = torch.randn(
        (batch, 32, 128), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    k_cache = torch.randn(
        (batch * pages, _PAGE_SIZE, 8, 128),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    v_cache = torch.randn(
        k_cache.shape, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    page_table = torch.arange(batch * pages, device="cuda", dtype=torch.int32)
    page_table = page_table.view(batch, pages)
    cache_seqlens = torch.full((batch,), _SEQLEN, device="cuda", dtype=torch.int32)
    config = get_config(q=q, k_cache=k_cache, max_seqlen_k=_SEQLEN)
    assert config.decode_stage == stage

    def launch() -> torch.Tensor:
        return launch_gluon_mha_decode_gfx1250(
            q, k_cache, v_cache, page_table, cache_seqlens, _SEQLEN
        )

    first = launch().clone()
    for _ in range(31):
        assert torch.equal(launch(), first)
