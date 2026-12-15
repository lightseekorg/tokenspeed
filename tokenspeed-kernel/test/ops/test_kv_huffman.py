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

"""Check byte histogram, bit packing and restoration against independent CPU data."""

import numpy as np
import pytest
import torch
from tokenspeed_kernel.ops.kvcache.huffman import (
    huffman_decode,
    huffman_encode,
    huffman_lookups,
    kv_byte_histogram,
    validate_huffman_slot,
)
from utils import assert_no_triton_compile


def _tables():
    # A one-bit code for the common byte. The other 255 symbols occupy
    # one eight-bit code and 254 nine-bit codes, all starting with 1.
    lengths = np.array([1, 8] + [9] * 254, dtype=np.uint8)
    codes = np.array([0, 128] + list(range(258, 512)), dtype=np.uint16)
    return huffman_lookups(
        np.stack((codes, codes[::-1])), np.stack((lengths, lengths[::-1]))
    )


def test_host_slot_must_fit_directory_and_shortest_possible_streams():
    # 513 bytes split into 257 and 256 bytes, needing 9 and 8 words
    # even at one bit per symbol. Two fields plus a five-word directory.
    for words, reason in [(4, "directory"), (38, "one-bit")]:
        with pytest.raises(ValueError, match=reason):
            validate_huffman_slot(
                layers=1, tokens=1, channels=513, slot_bytes=4 * words
            )
    validate_huffman_slot(layers=1, tokens=1, channels=513, slot_bytes=4 * 39)


def test_invalid_codebook():
    widths = np.full((1, 256), 8, dtype=np.uint8)
    with pytest.raises(ValueError, match="overlapping"):
        huffman_lookups(np.zeros_like(widths, dtype=np.uint16), widths)


def _buffers(pages, words):
    n, _, layers, tokens, channels = pages.shape
    groups = torch.zeros((2, layers, channels), device="cuda", dtype=torch.uint8)
    groups[1].fill_(1)
    enc, lut = (x.cuda() for x in _tables())
    slots = torch.full((n, words), -1, device="cuda", dtype=torch.int32)
    tails = torch.full(
        (n, max(0, 2 * layers * tokens * channels - 4 * (words - 1))),
        173,
        device="cuda",
        dtype=torch.uint8,
    )
    return groups, enc, lut, slots, tails


@pytest.mark.parametrize("shape", [(1, 1, 27), (2, 17, 101), (13, 64, 512)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_mixed_batch(shape):
    layers, _, channels = shape
    pages = torch.zeros((3, 2, *shape), dtype=torch.uint8, device="cuda")
    pages[:, 1].fill_(255)
    pages[1, 0].fill_(255)
    pages[1, 1].zero_()
    # Variable code lengths cross word boundaries. Leave room for final padding.
    pages[2, ..., ::5] = 13
    pages[2, ..., 1::9] = 1
    counts = torch.zeros((2, layers, channels, 256), dtype=torch.int64, device="cuda")
    kv_byte_histogram(pages[:1], counts)
    kv_byte_histogram(pages[1:], counts)
    raw = pages.cpu().numpy()
    hist = np.zeros(counts.shape, dtype=np.int64)
    for kind, layer in np.ndindex(2, layers):
        offsets = np.arange(channels) * 256
        hist[kind, layer] = np.bincount(
            (raw[:, kind, layer] + offsets).ravel(), minlength=channels * 256
        ).reshape(channels, 256)
    np.testing.assert_array_equal(counts.cpu().numpy(), hist)
    size = pages[0].numel()
    words = max(3, size // 5)
    g, enc, lut, slots, tails = _buffers(pages, words)
    huffman_encode(pages, g, enc, slots, tails)
    result = torch.empty_like(pages)
    result.fill_(119)
    for layer in reversed(range(layers)):
        huffman_decode(result, g, lut, slots, tails, first_layer=layer, layer_count=1)
        assert torch.all(result[:, :, :layer] == 119)
    torch.testing.assert_close(result, pages, rtol=0, atol=0)
    assert slots[0, 0] > 0 and slots[1, 0] == 0
    assert torch.all(tails[0] == 173)
    assert torch.equal(
        torch.cat((slots[1, 1:].view(torch.uint8), tails[1])), pages[1].flatten()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_no_recompile():
    from tokenspeed_kernel.ops.kvcache._triton.huffman import (
        _histogram,
        _measure,
        _plan,
        _transfer,
    )

    pages = torch.zeros((17, 2, 2, 13, 41), dtype=torch.uint8, device="cuda")
    g, enc, lut, slots, tails = _buffers(pages, 400)
    counts = torch.zeros((2, 2, 41, 256), device="cuda", dtype=torch.int64)
    dst = torch.empty_like(pages)

    def run(n):
        kv_byte_histogram(pages[:n], counts)
        huffman_encode(pages[:n], g, enc, slots[:n], tails[:n])
        huffman_decode(
            dst[:n], g, lut, slots[:n], tails[:n], first_layer=0, layer_count=2
        )
        huffman_decode(
            dst[:n], g, lut, slots[:n], tails[:n], first_layer=1, layer_count=1
        )

    run(1)
    with assert_no_triton_compile(_histogram, _measure, _plan, _transfer):
        for n in (0, 3, 16, 17):
            run(n)
    assert torch.equal(dst, pages)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_page_stride_above_int32():
    stride = 2**31 + 128
    if torch.cuda.mem_get_info()[0] < stride + 2**30:
        pytest.skip("requires space for two distant page views")
    pages = torch.empty_strided(
        (2, 2, 1, 8, 32), (stride, 256, 256, 32, 1), device="cuda", dtype=torch.uint8
    )
    pages.zero_()
    pages[0, 1].fill_(255)
    pages[1, 0].fill_(255)
    expected = pages.contiguous()
    counts = torch.zeros((2, 1, 32, 256), device="cuda", dtype=torch.int64)
    kv_byte_histogram(pages, counts)
    assert torch.all(counts[..., 0] == 8)
    assert torch.all(counts[..., 255] == 8)
    g, enc, lut, slots, tails = _buffers(pages, 96)
    huffman_encode(pages, g, enc, slots, tails)
    assert slots[0, 0] > 0 and slots[1, 0] == 0
    pages.fill_(123)
    huffman_decode(pages, g, lut, slots, tails, first_layer=0, layer_count=1)
    assert torch.equal(pages, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_long_codes_cross_word_with_unpaired_last_byte():
    # The first 24 bytes occupy 31 bits. Two 11-bit codes follow, then
    # one final byte whose missing partner must contribute no bits.
    lengths = np.array([[1] + [8] * 3 + [9] * 249 + [10, 11, 11]], dtype=np.uint8)
    codes = np.array(
        [[0, 128, 129, 130] + list(range(262, 511)) + [1022, 2046, 2047]],
        dtype=np.uint16,
    )
    enc, lut = (x.cuda() for x in huffman_lookups(codes, lengths))
    field = [0] * 23 + [1, 254, 255, 2]
    src = torch.tensor(field * 2, device="cuda", dtype=torch.uint8).view(1, 2, 1, 1, -1)
    groups = torch.zeros((2, 1, len(field)), device="cuda", dtype=torch.uint8)
    slots = torch.empty((1, 7), device="cuda", dtype=torch.int32)
    tails = torch.empty((1, src.numel() - 24), device="cuda", dtype=torch.uint8)
    huffman_encode(src, groups, enc, slots, tails)
    bits = "0" * 23 + "10000000" + "11111111110" + "11111111111" + "10000001"
    words = [int(bits[:32], 2), int(bits[32:].ljust(32, "0"), 2) - 2**32]
    assert slots.tolist() == [[7, 3, 5, *words, *words]]
    dst = torch.empty_like(src)
    huffman_decode(dst, groups, lut, slots, tails, first_layer=0, layer_count=1)
    assert torch.equal(src, dst)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_exact_fit_and_one_word_short():
    # One stream in each of K and V. Both start with 31 single-bit codes, then a
    # nine-bit code straddles the word boundary. Three header words plus four
    # data words fit exactly in seven words.
    src = torch.zeros((1, 2, 1, 1, 32), device="cuda", dtype=torch.uint8)
    src[:, 1].fill_(255)
    src[0, 0, 0, 0, -1] = 2
    src[0, 1, 0, 0, -1] = 253
    for words in (7, 6):
        g, enc, lut, slots, tails = _buffers(src, words)
        huffman_encode(src, g, enc, slots, tails)
        if words == 7:
            # The nine-bit symbol 100000010 leaves 00000010 in the next word.
            assert slots.tolist() == [[7, 3, 5, 1, 2 << 24, 1, 2 << 24]]
        else:
            assert slots[0, 0].item() == 0
        dst = torch.empty_like(src)
        huffman_decode(dst, g, lut, slots, tails, first_layer=0, layer_count=1)
        assert torch.equal(src, dst)
        with pytest.raises(ValueError, match="layer range"):
            huffman_decode(dst, g, lut, slots, tails, first_layer=1, layer_count=1)
        with pytest.raises(ValueError, match="expected contiguous"):
            huffman_encode(src, g, enc, slots, tails[:, :-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_graph_replay_changes_spill_decision():
    src = torch.zeros((2, 2, 3, 5, 73), dtype=torch.uint8, device="cuda")
    src[:, 1].fill_(255)
    dst = torch.empty_like(src)
    g, enc, lut, slots, tails = _buffers(src, 400)
    counts = torch.zeros((2, 3, 73, 256), dtype=torch.int64, device="cuda")

    def run():
        counts.zero_()
        kv_byte_histogram(src, counts)
        huffman_encode(src, g, enc, slots, tails)
        huffman_decode(dst, g, lut, slots, tails, first_layer=0, layer_count=3)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    for value in (127, 0):
        src[0, 0].fill_(value)
        src[0, 1].fill_(255 - value)
        graph.replay()
        assert torch.equal(dst, src)
        assert bool(slots[0, 0] == 0) == (value == 127)
        assert torch.all(counts[0, :, :, value] == (5 if value else 10))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_host_transfer_large_offsets():
    from tokenspeed_kernel.ops.kvcache._triton.huffman_transfer import (
        _fields,
        _load,
        _store,
    )
    from tokenspeed_kernel.ops.kvcache.huffman import huffman_fields, huffman_host

    stride = 2**31 + 32
    if torch.cuda.mem_get_info()[0] < stride + 2**30:
        pytest.skip("requires a distant arena row")
    arena = torch.empty(stride + 96, dtype=torch.uint8, device="cuda")
    arena[stride:] = torch.arange(96, dtype=torch.uint8, device="cuda")
    fields = torch.tensor([[[32, stride]], [[0, stride]]], device="cuda")
    pairs = torch.tensor([[1, 2], [1, 1]], device="cuda")
    pages = torch.empty((2, 2, 1, 1, 32), dtype=torch.uint8, device="cuda")
    # Parent padding and shuffled tail reservations must remain independent.
    heads = torch.full((2, 1, 1, 13), -7, dtype=torch.int32, pin_memory=True)
    spills = torch.full((2, 38), 9, dtype=torch.uint8, pin_memory=True)
    ids = torch.tensor([1, 0, 1, 0], device="cuda", dtype=torch.int32)
    slots = torch.full((2, 9), 37, device="cuda", dtype=torch.int32)
    slots[0, 0] = 0
    slots[1, :3] = torch.tensor([5, 3, 4], device="cuda")
    tails = torch.full((2, 32), 11, dtype=torch.uint8, device="cuda")

    def copy(n, tail_ids):
        huffman_fields(
            pages[:n],
            arena,
            fields,
            pairs[:n],
            first_layer=0,
            layer_count=1,
            gather=True,
        )
        for write in (True, False):
            if not write:
                slots[:n].zero_()
                tails[:n].zero_()
            huffman_host(
                pages[:n],
                pairs[:n],
                tail_ids,
                slots[:n],
                tails[:n],
                heads[..., :9],
                spills[:, :32],
                write=write,
                first_layer=0,
                layer_count=1,
            )

    copy(1, ids[:1])
    # Two int32 tail IDs per block shift the second chunk by eight bytes.
    with assert_no_triton_compile(_store, _load, _fields):
        copy(2, ids[2:])
    assert torch.equal(pages[1, 0].flatten(), arena[stride + 32 : stride + 64])
    assert torch.equal(pages[0, 1].flatten(), arena[stride : stride + 32])
    assert slots.tolist() == [[0] + [37] * 8, [5, 3, 4, 37, 37] + [0] * 4]
    assert torch.all(tails[0] == 11) and torch.all(tails[1] == 0)
    assert torch.all(heads[0, ..., 5:] == -7) and torch.all(heads[1, ..., 9:] == -7)
    assert torch.all(spills[0] == 9) and torch.all(spills[1, 32:] == 9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_mixed_host_pages_with_long_tail_and_partial_fields():
    from tokenspeed_kernel.ops.kvcache.huffman import huffman_fields, huffman_host

    # Odd field length leaves a partial tile and unequal stream lengths.
    size = 8195
    words = 1201
    src = torch.zeros((2, 2, 2, 1, size), dtype=torch.uint8, device="cuda")
    src[0, 1].fill_(255)
    src[1].fill_(17)
    pages = torch.empty_like(src)
    groups, enc, lut, slots, tails = _buffers(pages, words)
    tail = tails.shape[1]
    assert tail > words * 4
    pitch = size + 3
    rows = torch.full((3, 2, 2, pitch), 93, device="cuda", dtype=torch.uint8)
    rows[1:, ..., :size].copy_(src.squeeze(3))
    fields = torch.tensor(
        [[i * pitch, 4 * pitch] for i in range(4)], device="cuda"
    ).view(2, 2, 2)
    pairs = torch.tensor([[1, 2], [2, 1]], device="cuda")
    ids = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
    heads = torch.full((2, 1, 1, words + 3), -1, dtype=torch.int32, pin_memory=True)
    spills = torch.full((2, tail + 3), 59, dtype=torch.uint8, pin_memory=True)
    huffman_fields(
        pages, rows.view(-1), fields, pairs, first_layer=0, layer_count=2, gather=True
    )
    assert torch.equal(pages, src)
    huffman_encode(pages, groups, enc, slots, tails)
    used, raw = slots[:, 0].tolist()
    assert 0 < used < words and raw == 0
    for write in (True, False):
        if not write:
            slots.fill_(-1)
            tails.zero_()
            pages.fill_(31)
        huffman_host(
            pages,
            pairs,
            ids,
            slots,
            tails,
            heads[..., :words],
            spills[:, :tail],
            write=write,
            first_layer=0 if write else 1,
            layer_count=2 if write else 1,
        )
    huffman_decode(pages, groups, lut, slots, tails, first_layer=1, layer_count=1)
    rows.fill_(93)
    huffman_fields(
        pages, rows.view(-1), fields, pairs, first_layer=1, layer_count=1, gather=False
    )
    assert torch.equal(rows[1:, :, 1, :size], src[:, :, 1, 0])
    assert torch.all(rows[0] == 93) and torch.all(rows[:, :, 0] == 93)
    assert torch.all(rows[..., size:] == 93) and torch.all(pages[:, :, 0] == 31)
    assert torch.all(heads[1, ..., used:] == -1) and torch.all(
        heads[0, ..., words:] == -1
    )
    assert torch.all(spills[0, :tail] == 17) and torch.all(spills[0, tail:] == 59)
    assert torch.all(spills[1] == 59)
