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

"""Sliding-window MHA decode coverage for the released K3.1 DSpark geometry."""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.mha import torch_dense_attention
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for gfx1250 Gluon MHA decode tests",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.decode import (  # noqa: E402
    get_config,
    launch_gluon_mha_decode_gfx1250,
)

_PAGE_SIZE = 64
_HEAD_DIM = 64
_Q_HEADS = 12
_KV_HEADS = 2
_WINDOW_LEFT = 2047


def test_k31_dspark_window_uses_sliding_decode_config() -> None:
    q = torch.empty((4, _Q_HEADS, _HEAD_DIM), device="cuda", dtype=torch.bfloat16)
    k_cache = torch.empty(
        (1, _PAGE_SIZE, _KV_HEADS, _HEAD_DIM),
        device="cuda",
        dtype=torch.bfloat16,
    )

    config = get_config(
        q=q,
        k_cache=k_cache,
        max_seqlen_k=65536,
        window_left=_WINDOW_LEFT,
    )

    assert config.decode_stage == "sliding-gqa"
    assert config.num_kv_splits == 33


def test_k31_dspark_window_masks_partial_first_page() -> None:
    generator = torch.Generator(device="cuda").manual_seed(20261119)
    cache_lengths = [1, 2048, 2049, 4093]
    pages_per_request = [math.ceil(length / _PAGE_SIZE) for length in cache_lengths]
    table_width = max(pages_per_request)
    num_pages = sum(pages_per_request)

    q = torch.randn(
        len(cache_lengths),
        _Q_HEADS,
        _HEAD_DIM,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    k_cache = torch.randn(
        num_pages + 1,
        _PAGE_SIZE,
        _KV_HEADS,
        _HEAD_DIM,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    v_cache = torch.randn(
        k_cache.shape,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    permutation = torch.randperm(num_pages, device="cuda", generator=generator)
    page_table = torch.full(
        (len(cache_lengths), table_width),
        num_pages,
        device="cuda",
        dtype=torch.int32,
    )
    offset = 0
    for request, pages in enumerate(pages_per_request):
        page_table[request, :pages] = permutation[offset : offset + pages]
        offset += pages
    cache_seqlens = torch.tensor(cache_lengths, device="cuda", dtype=torch.int32)

    actual = launch_gluon_mha_decode_gfx1250(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max(cache_lengths),
        window_left=_WINDOW_LEFT,
    )

    expected = []
    window_size = _WINDOW_LEFT + 1
    for request, (length, pages) in enumerate(
        zip(cache_lengths, pages_per_request, strict=True)
    ):
        physical_pages = page_table[request, :pages].long()
        keys = k_cache[physical_pages].flatten(0, 1)[:length]
        values = v_cache[physical_pages].flatten(0, 1)[:length]
        keys = keys[-window_size:]
        values = values[-window_size:]
        output, _ = torch_dense_attention(
            q[request : request + 1],
            keys,
            values,
            scale=_HEAD_DIM**-0.5,
            causal_offset=None,
            window_left=None,
            sinks=None,
        )
        expected.append(output[0])
    expected = torch.stack(expected)

    torch.testing.assert_close(
        actual.float(), expected.float(), atol=2e-2, rtol=2e-2
    )
