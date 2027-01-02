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

"""Compare a whole direct write against the staged Host image."""

import numpy as np
import pytest
import torch
from tokenspeed_kernel.ops.kvcache.cute_dsl import _huffman_layout
from tokenspeed_kernel.ops.kvcache.huffman import (
    huffman_encode,
    huffman_host,
    huffman_lookups,
    plan_huffman_write,
)
from tokenspeed_kernel.registry import KernelRegistry
from utils import assert_no_cute_compile, detected_platform, is_nvidia


def test_write_geometry():
    # Full streams, complete scan groups and room for the table plus one warp.
    assert _huffman_layout(3, 32, 256, 6, 64 << 10) is not None
    assert _huffman_layout(17, 64, 512, 40, 227 << 10) is not None
    assert _huffman_layout(3, 64, 257, 6, 227 << 10) is None
    assert _huffman_layout(1, 64, 64, 6, 227 << 10) is None
    assert _huffman_layout(3, 64, 256, 256, 227 << 10) is None


@pytest.mark.skipif(
    not is_nvidia()
    or not KernelRegistry.get().get_for_operator(
        "kvcache", "plan_huffman_write", platform=detected_platform()
    ),
    reason="requires the NVIDIA CuTe DSL writer",
)
@pytest.mark.parametrize("layers,channels,far", [(13, 512, False), (3, 256, True)])
def test_direct_huffman_write(layers, channels, far):
    # The compact case spans 52 scan groups, including the carry past 32.
    # Only the distant row case needs a Device block past 2 GiB.
    if far and torch.cuda.mem_get_info()[0] < 3 << 30:
        pytest.skip("requires a distant arena row")
    tokens = 64
    field = 2 * tokens * channels
    stride = (2**30 if far else 2 * layers * field) + 3
    width = tokens * channels // 512
    lengths = np.array([1, 8] + [9] * 254, dtype=np.uint8)
    codes = np.array([0, 128] + list(range(258, 512)), dtype=np.uint16)
    enc, _ = huffman_lookups(
        np.stack((codes, codes[::-1])), np.stack((lengths, lengths[::-1]))
    )
    enc = enc.cuda()
    groups = torch.arange(channels, device="cuda").div(width, rounding_mode="floor") % 2
    groups = groups.expand(2, layers, channels).to(torch.uint8).contiguous()
    pages = (
        (groups[:, :, None, :] * 255)
        .expand(4, 2, layers, tokens, channels)
        .contiguous()
    )
    # One long window forces two flushes. Page zero fits exactly, the next
    # needs one more word. Page two also splits codes across the half boundary.
    pages[:2, 0, 0].view(2, 512, width)[:, :, :16] = 13
    pages[1, 0, 1, 0, 0] = 13
    pages[2, :, 0, :17, ::7] = 1
    words = 1 + 2 * layers * width * 17 + 16 * 128
    tail = pages[0].numel() - 4 * (words - 1)
    pairs = torch.tensor([[2, 4], [1, 1]], device="cuda")
    ids = torch.tensor([4, 2, 3, 0], device="cuda", dtype=torch.int32)
    arena = torch.empty(
        2 * stride + 2 * layers * field, dtype=torch.uint8, device="cuda"
    )
    fields = torch.tensor(
        [[i * field, stride] for i in reversed(range(2 * layers))], device="cuda"
    ).view(2, layers, 2)
    for i, block in enumerate((2, 1)):
        data = pages[2 * i : 2 * i + 2].view(2, 2 * layers, -1).transpose(0, 1).flip(0)
        arena[block * stride :][: data.numel()].copy_(data.flatten())

    def host_rows():
        heads = torch.full((2, 4 * words + 3), -1, pin_memory=True, dtype=torch.int32)
        spills = torch.full((5, tail + 7), 173, pin_memory=True, dtype=torch.uint8)
        return heads, spills, heads[:, :-3].view(2, 2, 2, words), spills[:, :tail]

    heads, spills, slots, tails = host_rows()
    writer = plan_huffman_write(
        arena, fields, groups, enc, slots, tails, tokens_per_page=tokens
    )
    assert writer is not None
    writer(pairs[:1], ids[:2])

    expected, expected_spills, ref_slots, ref_tails = host_rows()
    tmp = torch.empty((4, words), dtype=torch.int32, device="cuda")
    raw = torch.empty((4, tail), dtype=torch.uint8, device="cuda")
    huffman_encode(pages, groups, enc, tmp, raw)
    huffman_host(
        pages,
        pairs,
        ids,
        tmp,
        raw,
        ref_slots,
        ref_tails,
        write=True,
        first_layer=0,
        layer_count=layers,
    )
    torch.cuda.synchronize()
    # Discard the warmup writes before checking completion on a different stream.
    heads.fill_(-1)
    spills.fill_(173)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), assert_no_cute_compile():
        writer(pairs, ids)
    stream.synchronize()
    assert ref_slots[1, 1, :, 0].tolist() == [words, 0]
    assert 0 < ref_slots[0, 0, 0, 0] < words
    assert torch.equal(heads, expected)
    assert torch.equal(spills, expected_spills)
