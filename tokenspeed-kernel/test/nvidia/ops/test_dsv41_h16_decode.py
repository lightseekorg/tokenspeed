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
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41.cute_dsl import supports_h16_decode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not supports_h16_decode(),
    reason="requires SM100-SM103 and PTX 9.2",
)


def _inputs(rows, dtype):
    torch.manual_seed(983)
    q = torch.randn(rows, 20, 512, device="cuda", dtype=torch.bfloat16)[:, :16]
    args = [q]
    for name, width, count in (("swa", 528, 128), ("global", 288, 512)):
        cache = torch.empty(12, 2, 64, width, dtype=torch.uint8, device="cuda")[:, 1]
        data = torch.randn(768, 512, device="cuda", dtype=q.dtype)
        dsv41.cache_scatter(data, cache, torch.arange(768, device="cuda"), name)
        slots = torch.randint(0, 768, (rows, count + 32), device="cuda", dtype=dtype)[
            :, :count
        ]
        slots[:, 7::11] = -1
        slots[:, 19::29] = 780
        lens = torch.randint(0, count, (rows,), device="cuda", dtype=dtype)
        lens[0] = 0
        if rows > 1:
            lens[-1] = count
        args.extend([cache, slots, lens])
    sink = torch.randn(16, device="cuda")
    sink[2] = torch.inf
    sink[3] = -torch.inf
    positions = torch.arange(-1, rows - 1, device="cuda", dtype=dtype)
    angle = torch.randn(64, 32, device="cuda")
    table = torch.cat((angle.cos(), angle.sin()), dim=1)
    return (*args, sink, 512**-0.5, positions, table)


def _reference(args):
    q, sw, si, sl, extra, ei, el, sink, scale, pos, freq = args
    values, masks = [], []
    for field, slots, lens, name in ((sw, si, sl, "swa"), (extra, ei, el, "global")):
        values.append(dsv41.cache_gather(field, slots, name, None).float())
        active = torch.arange(slots.size(1), device=q.device) < lens[:, None]
        masks.append(active & (slots >= 0) & (slots < field.size(0) * 64))
    kv = torch.cat(values, dim=1)
    valid = torch.cat(masks, dim=1)
    logits = q.float() @ kv.transpose(1, 2) * scale
    logits.masked_fill_(~valid[:, None, :], -torch.inf)
    prob = torch.cat((logits, sink[None, :, None].expand(q.size(0), 16, 1)), 2).softmax(
        -1
    )
    out = prob[:, :, :-1].nan_to_num() @ kv
    return dsv41.rope_quantize_fp8_grouped(out.bfloat16(), pos, freq, 2)


def _unpack(result):
    codes, words = result
    shifts = torch.arange(0, 32, 8, device=words.device)
    exp = ((words[..., None] >> shifts) & 255).flatten(-2)
    return codes.float() * torch.exp2((exp.float() - 127).repeat_interleave(32, -1))


@pytest.mark.parametrize("rows", [6, 12, 18, 24, 29, 30])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_decode_matches_joint_softmax_and_replays_live_selections(rows, dtype):
    args = _inputs(rows, dtype)
    expected = _reference(args)
    actual = dsv41.h16_decode(*args)
    assert actual[0].stride() == expected[0].stride()
    assert actual[1].stride() == expected[1].stride()
    # Inverse RoPE can turn +0 into -0. Compare zero values and require
    # their encodings to match the unfused quantizer.
    for index in (0, (slice(None), 0, slice(1024, 1536))):
        assert not actual[0][index].float().any()
        assert torch.equal(
            actual[0][index].view(torch.uint8), expected[0][index].view(torch.uint8)
        )
    aligned = (rows + 3) // 4 * 4
    padding = actual[1].as_strided((aligned, 2, 32), actual[1].stride())[rows:]
    assert not padding.any()
    left, right = _unpack(actual), _unpack(expected)
    # Small changes to the order of the FP32 reduction can cross FP8 bin
    # boundaries. The aggregate error must remain below one percent.
    assert (left - right).norm() < 0.01 * right.norm()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dsv41.h16_decode(*args)
    for field in (3, 6):
        args[field].fill_(1)
        args[9].add_(1)
        graph.replay()
        ref = dsv41.h16_decode(*args)
        for actual_tensor, expected_tensor in zip(captured, ref, strict=True):
            assert torch.equal(
                actual_tensor.contiguous().view(torch.uint8),
                expected_tensor.contiguous().view(torch.uint8),
            )


def test_h16_inverse_rope_respects_table_extent():
    args = list(_inputs(3, torch.int64))
    table = args[-1]
    # Keep a real backing row beyond the view to detect unmasked reads.
    table[1, :32].fill_(1)
    table[1, 32:].zero_()
    expected = dsv41.h16_decode(*args)
    args[-1] = table[:1]
    table[1].zero_()
    actual = dsv41.h16_decode(*args)
    assert torch.equal(actual[0].float(), expected[0].float())
    assert torch.equal(actual[1], expected[1])


def test_h16_reuses_jit_across_batches():
    from utils import assert_no_cute_compile

    inputs = [_inputs(n, torch.int32) for n in (6, 1, 7, 12, 16, 18, 24, 29, 30)]
    dsv41.h16_decode(*inputs[0])
    with assert_no_cute_compile():
        for args in inputs[1:]:
            dsv41.h16_decode(*args)


@pytest.mark.parametrize("field", [1, 4])
def test_h16_large_offsets_with_only_one_valid_slot(field):
    args = list(_inputs(2, torch.int32))
    args[3].zero_()
    args[6].zero_()
    args[7].fill_(-torch.inf)
    args[field + 2].fill_(1)
    args[field + 1][:, 0] = 0
    expected = _reference(args)
    cache = args[field]
    # Only the last page is touched, and it lies beyond a 32-bit byte offset.
    width = cache.size(2)
    last = 2**31 // (64 * width) + 1
    big = torch.empty((last + 1, 64, width), device="cuda", dtype=torch.uint8)
    big[-1].copy_(cache[0])
    args[field] = big
    args[field + 1][:, 0] = last * 64
    got = dsv41.h16_decode(*args)
    assert torch.equal(got[0].view(torch.uint8), expected[0].view(torch.uint8))
    assert torch.equal(got[1], expected[1])


@pytest.mark.parametrize("rows", [6, 12, 18, 24, 29, 30])
def test_h16_projection_overlap_orders_graph_outputs(rows):
    from tokenspeed_kernel.ops.gemm import (
        grouped_fp8_projection_quantize_fp8,
        prepare_grouped_fp8_projection,
    )
    from tokenspeed_kernel.platform import pdl_enabled

    inputs = _inputs(rows, torch.int32)
    weights = (torch.randn((2048, 4096), device="cuda") * 24).to(torch.float8_e4m3fn)
    packed = prepare_grouped_fp8_projection(
        weights, torch.full((2048, 128), 119, device="cuda", dtype=torch.uint8), 2
    )

    def forward():
        return grouped_fp8_projection_quantize_fp8(
            *dsv41.h16_decode(*inputs), weights.view(2, 1024, 4096), packed
        )

    saved = pdl_enabled()
    try:
        pdl_enabled(True)
        forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward()
        pdl_enabled(False)
        for _ in range(8):
            inputs[0].normal_()
            expected = forward()
            graph.replay()
            assert torch.equal(
                expected[0].view(torch.uint8), captured[0].view(torch.uint8)
            )
            assert torch.equal(expected[1], captured[1])
    finally:
        pdl_enabled(saved)


def test_h16_geometry():
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    limit = 2 * device.multi_processor_count // 10
    query = torch.empty(limit + 1, 16, 512, device="cuda", dtype=torch.bfloat16)
    assert dsv41.can_use_h16_decode(query[:limit], 2, 512)
    assert not dsv41.can_use_h16_decode(query, 2, 512)
    assert not dsv41.can_use_h16_decode(query, 2, 64)
    assert not dsv41.can_use_h16_decode(query[:0], 2, 512)
    assert not dsv41.can_use_h16_decode(query[:6], 1, 512)
    assert not dsv41.can_use_h16_decode(query[:6, :8], 2, 512)
    assert not dsv41.can_use_h16_decode(query[:6], 2, 511)
    assert not dsv41.can_use_h16_decode(query[:6].float(), 2, 512)


@pytest.mark.parametrize("width", [64, 128, 192, 320, 448])
def test_h16_shorter_paged_selection(width):
    args = list(_inputs(7, torch.int32))
    args[5] = args[5][:, :width]
    args[6].clamp_max_(width)
    reference = _unpack(_reference(args))
    decoded = _unpack(dsv41.h16_decode(*args))
    assert (decoded - reference).norm() < 0.01 * reference.norm()
