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
from tokenspeed_kernel.ops.kvcache.kv4 import (
    KV4Codebook,
    KV4Pages,
)
from tokenspeed_kernel.ops.kvcache.triton import store_kv_cache
from utils import assert_no_triton_compile


def test_kv4_nearest_centers_preserve_scale_and_round_only_once():
    book = KV4Codebook.build(torch.device("cpu"))
    x = torch.arange(127, dtype=torch.uint8)
    assert torch.equal(book.rounded.diagonal(), x)
    assert not book.rounded[:, 0].any()
    assert torch.equal(book.rounded.gather(1, book.rounded.long()), book.rounded)
    assert torch.equal(book.levels.gather(1, book.codes.long()), book.rounded)
    values = x.view(torch.float8_e4m3fn).double()
    error = (
        book.levels.view(torch.float8_e4m3fn).double()[:, None] - values[:, None]
    ).abs()
    assert torch.equal(book.codes.long(), error.argmin(-1))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires mapped CUDA Host memory"
)
def test_kv4_write_and_reload_in_consumer_order():
    from tokenspeed_kernel.ops.kvcache._triton.kv4 import _transfer
    from tokenspeed_kernel.ops.kvcache.triton import _store_kv_cache_kernel

    # Two K/V pairs. The raw draft precedes the target in physical memory.
    book = KV4Codebook.build(torch.device("cuda"))
    size = 256
    pages = torch.randint(0, 256, (4, 4, size), dtype=torch.uint8, device="cuda")
    pages[:, 2:].bitwise_and_(0xFB)  # exclude NaNs from the numerical reference
    arena = pages.flatten()
    original = pages.clone()
    # A physical block spans 16 rows, four of them in each field.
    slots = torch.tensor([0, *range(48, 52), *range(16, 20)], device="cuda")
    k = arena[512:].view(-1, 1, 64)[:52]
    v = arena[768:].view(-1, 1, 64)
    fields = torch.tensor(
        [[[512, 1024], [768, 1024]], [[0, 1024], [256, 1024]]], device="cuda"
    )
    pairs = torch.tensor([[1, 2], [3, 3]], device="cuda")
    parent = torch.full((2, 1632), 37, dtype=torch.uint8, pin_memory=True)
    cache = KV4Pages(arena, parent, fields, book, size, 1)
    assert (cache.packing, cache.page_bytes) == (2, 800)

    def scatter(loc):
        store_kv_cache(k[loc], v[loc], k, v, loc, kv4_codebook=book)

    scatter(slots)
    expected = original.clone()
    for i in (1, 3):
        group = original[i, 2:].view(-1, 16)
        mag = (group & 127).long()
        y = book.rounded[mag.amax(dim=1, keepdim=True), mag]
        expected[i, 2:].copy_(torch.where(y == 0, 0, y | (group & 128)).view(2, size))
    assert torch.equal(pages, expected)
    cache.transfer(pairs, first_layer=0, layer_count=2, write=True)
    pages[1::2].zero_()
    cache.transfer(pairs, first_layer=0, layer_count=1, write=False)
    assert torch.equal(pages[1::2, 2:], expected[1::2, 2:])
    assert not pages[1::2, :2].any()
    with assert_no_triton_compile(_store_kv_cache_kernel, _transfer):
        cache.transfer(pairs, first_layer=1, layer_count=1, write=False)
        scatter(slots[:3])
        cache.transfer(pairs[:1], first_layer=0, layer_count=2, write=True)
    assert torch.equal(pages, expected)
    assert (parent[:, 1600:] == 37).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kv4_prologue_rounds_after_rotary_and_replays_with_new_slots():
    from tokenspeed_kernel.ops.attention.prologue import (
        HeadKVCache,
        RopeStyle,
        Rotary,
        gqa_prologue,
    )
    from tokenspeed_kernel.ops.attention.prologue.triton import _gqa_prologue_kernel

    # Partial Neox rotation rearranges channels across 16-value groups.
    q, k, v = torch.randn(3, 5, 96, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(5, device="cuda")
    cos_sin = torch.randn(5, 48, device="cuda")
    slots = torch.tensor([1, 2, 0, 0, 0], device="cuda")
    book = KV4Codebook.build(q.device)
    raw = torch.zeros(2, 6, 1, 96, device="cuda", dtype=torch.float8_e4m3fn)
    rounded = torch.zeros_like(raw)

    def run(rows, dst, codebook):
        return gqa_prologue(
            q[:rows],
            k[:rows],
            v[:rows],
            norm=None,
            rotary=Rotary(cos_sin, positions[:rows], RopeStyle.NEOX, None),
            cache=HeadKVCache(dst[0], dst[1], None, slots[:rows], codebook),
            query_dtype=q.dtype,
            return_kv=True,
            solution=None,
            override=None,
        )

    run(5, rounded, book)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live = run(5, rounded, book)
    slots.copy_(torch.tensor([4, 1, 3, 5, 0], device="cuda"))
    plain = run(5, raw, None)
    rounded.zero_()
    graph.replay()
    assert torch.equal(live.q, plain.q) and torch.equal(live.k, plain.k)
    assert torch.equal(live.v, plain.v)
    raw[:, 0].zero_()
    groups = raw.view(torch.uint8).view(-1, 16)
    mag = (groups & 127).long()
    y = book.rounded[mag.amax(1, keepdim=True), mag]
    expected = torch.where(y == 0, 0, y | (groups & 128))
    assert torch.equal(rounded.view(torch.uint8).view_as(expected), expected)
    with assert_no_triton_compile(_gqa_prologue_kernel):
        run(3, rounded, book)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kv4_far_slot_and_block_address():
    # Touch only the last two fields. Both slot*width and block*stride exceed int32.
    width = 64
    offset = 1 << 31
    arena = torch.empty(offset + 2 * width, dtype=torch.uint8, device="cuda")
    arena[-2 * width :].fill_(42)
    arena[offset] = 1
    rows = arena.view(-1, 1, width)
    book = KV4Codebook.build(arena.device)
    slots = torch.tensor([offset // width], device=arena.device)
    src = arena[-2 * width :].clone().view(2, 1, width)
    store_kv_cache(
        src[:1],
        src[1:],
        rows[:-1],
        rows[1:],
        slots,
        kv4_codebook=book,
    )
    fields = torch.tensor([[[0, 128], [64, 128]]], device=arena.device)
    pairs = torch.tensor([[offset // 128, 1]], device=arena.device)
    host = torch.empty((1, 72), dtype=torch.uint8, pin_memory=True)
    cache = KV4Pages(arena, host, fields, book, width, 1)
    for write in (True, False):
        if not write:
            arena[-2 * width :].zero_()
        cache.transfer(pairs, first_layer=0, layer_count=1, write=write)
    assert arena[offset] == 0
    assert (arena[offset + 1 :] == 42).all()
