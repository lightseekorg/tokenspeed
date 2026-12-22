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

"""Paged MLA scatter/gather and block-split FP8 index storage."""

import pytest
import torch
from tokenspeed_kernel.ops.kvcache.triton import (
    get_mla_kv_buffer_triton,
    index_k_block_split_scatter,
    set_mla_kv_buffer_triton,
)


@pytest.mark.parametrize("rank,page_size", [(512, 64), (1024, 32)])
@pytest.mark.parametrize("rows", [9, 513])
def test_mla_paged_scatter_gather_preserves_other_fields(rank, page_size, rows):
    pages = (rows + page_size - 1) // page_size + 2
    storage = torch.full((pages, page_size + 3, 1, rank + 64), 7, device="cuda").to(
        torch.float8_e4m3fn
    )
    cache = storage[:, :page_size]
    src = torch.randn(rows, 1, rank + 64, device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm((pages - 1) * page_size, device="cuda")[:rows] + page_size
    mask = torch.arange(rows, device="cuda") % 3 != 0
    set_mla_kv_buffer_triton(
        cache,
        slots,
        src[..., :rank],
        src[..., rank:],
        enable_pdl=False,
        write_mask=mask,
    )
    nope = torch.empty_like(src[..., :rank])
    rope = torch.empty_like(src[..., rank:])
    get_mla_kv_buffer_triton(cache, slots, nope, rope, enable_pdl=False)
    expected = src.to(torch.float8_e4m3fn).to(torch.bfloat16)
    expected[~mask] = 7
    torch.testing.assert_close(
        torch.cat((nope, rope), dim=-1), expected, rtol=0, atol=0
    )
    assert torch.all(storage[:, page_size:].float() == 7)
    assert torch.all(cache[0].float() == 7)


def test_mla_kv_write_warmup_prepares_every_row_bucket():
    """A prefill writes as many latent rows as it commits, and each row
    count's launch shape keys its own kernel. Under warmup one write
    compiles them all, so no later write compiles."""
    from tokenspeed_kernel.ops.kvcache import triton as kvcache_triton
    from utils import assert_warmup_covers

    rank, page_size, rows = 512, 64, 16384
    pages = rows // page_size + 1
    cache = torch.zeros(
        (pages, page_size, 1, rank + 64), device="cuda", dtype=torch.float8_e4m3fn
    )
    src = torch.randn(rows, 1, rank + 64, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="cuda") + page_size

    def write(count, warm_variants=False):
        set_mla_kv_buffer_triton(
            cache,
            slots[:count],
            src[:count, ..., :rank],
            src[:count, ..., rank:],
            enable_pdl=False,
            write_mask=None,
            warm_variants=warm_variants,
        )

    assert_warmup_covers(
        (
            kvcache_triton._set_mla_kv_buffer_kernel,
            kvcache_triton._set_mla_kv_buffer_per_loc_kernel,
        ),
        lambda: write(8191, warm_variants=True),
        write,
        (1, 300, 511, 512, 2047, 2048, 8192, 16384),
    )
    nope = torch.empty_like(src[..., :rank])
    rope = torch.empty_like(src[..., rank:])
    get_mla_kv_buffer_triton(cache, slots, nope, rope, enable_pdl=False)
    torch.testing.assert_close(
        torch.cat((nope, rope), dim=-1),
        src.to(torch.float8_e4m3fn).to(torch.bfloat16),
        rtol=0,
        atol=0,
    )


def test_index_scatter_uses_physical_page_stride():
    page_size, head_dim, pages = 64, 128, 4
    width = head_dim + 4
    storage = torch.full(
        (pages, page_size + 8, width), 17, device="cuda", dtype=torch.uint8
    )
    cache = storage[:, :page_size]
    slots = torch.tensor([63, 64, 127, 129, 250], device="cuda")
    keys = torch.randn(5, head_dim, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.arange(1, 6, device="cuda", dtype=torch.float32).unsqueeze(-1)
    mask = torch.tensor([1, 1, 0, 1, 1], device="cuda").bool()
    index_k_block_split_scatter(
        cache,
        keys,
        scales,
        slots,
        page_size=page_size,
        head_dim=head_dim,
        group_size=128,
        write_mask=mask,
    )
    raw_pages = cache.view(pages, page_size * width)
    key_view = raw_pages[:, : page_size * head_dim].view(pages, page_size, head_dim)
    scale_view = (
        raw_pages[:, page_size * head_dim :]
        .view(torch.float32)
        .view(pages, page_size, 1)
    )
    page, offset = slots // page_size, slots % page_size
    assert torch.equal(key_view[page[mask], offset[mask]], keys.view(torch.uint8)[mask])
    torch.testing.assert_close(scale_view[page[mask], offset[mask]], scales[mask])
    assert torch.all(key_view[page[~mask], offset[~mask]] == 17)
    assert torch.all(storage[:, page_size:] == 17)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_set_mla_kv_buffer_per_loc_warmup_covers_all_buckets():
    """One launch under kernel_warmup prepares all three per-loc buckets."""
    from tokenspeed_kernel.ops.kvcache.triton import _set_mla_kv_buffer_per_loc_kernel
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_warmup_covers

    rank, rope, page_size = 512, 64, 64
    max_rows = 16384
    pages = max_rows // page_size + 2
    cache = torch.zeros(
        pages, page_size, 1, rank + rope, device="cuda", dtype=torch.bfloat16
    )
    src = torch.randn(max_rows, 1, rank + rope, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(max_rows, device="cuda", dtype=torch.int64)

    def run(rows: int) -> None:
        set_mla_kv_buffer_triton(
            cache,
            slots[:rows],
            src[:rows, :, :rank],
            src[:rows, :, rank:],
            enable_pdl=False,
            write_mask=None,
        )

    def warm() -> None:
        with kernel_warmup(enabled=True):
            run(2048)

    assert_warmup_covers(
        (_set_mla_kv_buffer_per_loc_kernel,),
        warm,
        run,
        (512, 1024, 2048, 4096, 16384),
    )
