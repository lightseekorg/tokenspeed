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

"""Ascend V4.1 compressor pairing and group-slot addressing."""

import pytest
import torch

pytest.importorskip("torch_npu")
from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
    torch_dsv41_compressor_pairs,
)
from tokenspeed_kernel.ops.attention.dsv41 import compressor_metadata
from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
    _group_slots_kernel,
    bounded_group_slots,
)
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not current_platform().is_ascend_950, reason="requires Ascend 950"
)


@pytest.mark.parametrize("n", [1, 263])
def test_compressor_metadata_refresh(n):
    # The first row of each span can have a predecessor in the tail cache.
    indices = torch.arange(n)
    requests = (1 - indices // 133).int()
    positions = indices % 133 + 1
    positions[11::37] = -1
    r = torch.empty(n * 3, dtype=torch.int32, device="npu")[::3]
    p = torch.empty(n * 2, dtype=torch.int64, device="npu")[::2]
    p.copy_(positions)
    r.copy_(requests)
    table = torch.ones((2, 134), dtype=torch.int32, device="npu")[:, ::2]
    table[:, 1::7] = 3
    table[:, 4::9] = 0
    expected = torch_dsv41_compressor_pairs(positions, requests, table.cpu(), 3)
    out = tuple(torch.empty_like(value, device="npu") for value in expected)
    compressor_metadata(p, r, table, 3, *out)
    for got, want in zip(out, expected, strict=True):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        compressor_metadata(p, r, table, 3, *out)
    p.add_(1)
    table[:, ::3] = 2
    graph.replay()
    for got, want in zip(
        out,
        torch_dsv41_compressor_pairs(p.cpu(), requests, table.cpu(), 3),
        strict=True,
    ):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize("width", [1, 3, 129])
def test_bounded_slots_strides_and_large_page(width):
    positions = (torch.arange(4 * width).view(4, width) % 193) - 1
    requests = torch.tensor([1, 0, -1, 2], dtype=torch.int32)[:, None]
    table = torch.tensor([[0, 7, 8], [40_000_000, 1, -1]], dtype=torch.int32)
    p = positions.to("npu")
    r = requests.to("npu").expand_as(p)
    t = torch.zeros((2, 6), device="npu", dtype=torch.int32)[:, ::2]
    t.copy_(table)
    args = (64, 1, 1, 40_000_001)
    actual = bounded_group_slots(p, r, t, *args)
    expected = bounded_group_slots(
        positions, requests.expand_as(positions), table, *args
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if width > 1:
        assert actual.cpu()[0, 1].item() == 64 * 40_000_000


def test_slot_matrix_width_changes_without_recompiling():
    positions = torch.arange(4 * 137, device="npu").view(4, 137)
    requests = torch.zeros((4, 1), dtype=torch.int32, device="npu")
    table = torch.full((1, 9), 3, dtype=torch.int32, device="npu")

    def check(width):
        p = positions[:, :width].contiguous()
        got = bounded_group_slots(p, requests.expand_as(p), table, 64, 1, 1, 4)
        torch.testing.assert_close(got.cpu(), 192 + p.cpu() % 64, atol=0, rtol=0)

    check(16)
    with assert_no_triton_compile(_group_slots_kernel):
        for width in (1, 33, 64, 137):
            check(width)


@pytest.mark.parametrize("with_history", [False, True])
def test_admission_rows(with_history):
    from tokenspeed_kernel.ops.metadata import (
        bind_stop_rows,
        reset_request_rows,
    )

    device = "npu"
    valid = torch.tensor([12, 1, 0, 5], device=device, dtype=torch.int32)
    ready = torch.ones_like(valid, dtype=torch.bool)
    stopped = ready.clone()
    tail = torch.zeros(4, 3, dtype=torch.int64, device=device) if with_history else None
    seed = torch.zeros_like(ready) if with_history else None
    ids = torch.full((4, 16), 77, dtype=torch.int32, device=device)
    limits = torch.full_like(valid, 8)
    rows = bind_stop_rows([3, 1], [(7, (10, 11)), (23, ())], ids, limits)
    reset_request_rows(
        rows, torch.tensor([19, 45], device=device), valid, ready, stopped, tail, seed
    )
    assert rows.cpu().tolist() == [3, 1]
    assert valid.cpu().tolist() == [12, 45, 0, 19]
    assert ready.cpu().tolist() == stopped.cpu().tolist() == [True, False, True, False]
    assert limits.cpu().tolist() == [8, 23, 8, 7]
    assert ids.cpu().tolist() == [[77] * 16, [-1] * 16, [77] * 16, [10, 11] + [-1] * 14]
    if with_history:
        assert tail.cpu().tolist() == [[0] * 3, [-1] * 3, [0] * 3, [-1] * 3]
        assert seed.cpu().tolist() == [False, True, False, True]


def test_bind_stop_rows_int32_limits():
    from tokenspeed_kernel.ops.metadata import bind_stop_rows

    ids = torch.full((2, 4), -1, dtype=torch.int32, device="npu")
    limits = torch.zeros(2, dtype=torch.int32, device="npu")
    low, high = -(2**31), 2**31 - 1
    bind_stop_rows([0, 1], [(low, (11,)), (high, (22,))], ids, limits)
    for limit in (low - 1, high + 1):
        with pytest.raises(OverflowError, match="int32"):
            bind_stop_rows([0], [(limit, (33,))], ids, limits)
    assert limits.tolist() == [low, high]
    assert ids.tolist() == [[11, -1, -1, -1], [22, -1, -1, -1]]


@pytest.mark.parametrize("extends", [1, 3])
@pytest.mark.parametrize("bind", [True, False])
def test_prefill_input_and_padding(extends, bind):
    from tokenspeed_kernel.ops.metadata import (
        PrefillAdmission,
        PrefillTokenIds,
        prefill_input_rows,
    )

    n, capacity, total = 3, 73, 36
    lens = torch.tensor([3, 31, 2] + [99] * 77, dtype=torch.int32, device="npu")
    req = torch.tensor([2, 1, 0, 9, 8], dtype=torch.int64, device="npu")
    values = torch.tensor([7, 5, 9], device="npu")
    prefix = torch.tensor([62, 210, 78], device="npu")
    pos = torch.full((capacity,), -19, device="npu")
    ids = torch.full((capacity,), 8, dtype=torch.int32, device="npu")
    mrope = torch.full((3, capacity), -2, device="npu")
    writable = req.clone()
    seqs = torch.full((5,), -55, device="npu")
    row_slots = torch.full((3, 5), -99, dtype=torch.int64, device="npu")
    e = torch.full((5,), -1, dtype=torch.int32, device="npu")
    prompt = e.clone()
    prefix.fill_(-1)
    last = torch.empty(n, dtype=torch.int32, device="npu")
    ready = torch.ones(3, device="npu", dtype=torch.bool)
    stopped = ready.clone()
    seed = ~ready
    tail = torch.zeros((3, 3), dtype=torch.int64, device="npu")
    stops = torch.full((3, 9), 77, dtype=torch.int32, device="npu")
    limits = stops[:, 0].clone()
    admission = (
        PrefillAdmission(
            [(1, 24, [7, 11]), (0, 12, [])], ready, stopped, tail, seed, stops, limits
        )
        if bind
        else None
    )
    raw = torch.full_like(ids, -4)
    shifted = torch.full_like(ids, -2)
    pc = sum([3, 31, 2][:extends])
    pair = (
        PrefillTokenIds(list(range(pc)), list(range(-pc, 0)), raw, shifted)
        if bind
        else None
    )
    rebound = prefill_input_rows(
        [3, 31, 2],
        [2, 1, 0],
        [1, 2, 3],
        [2],
        [62, 210, 78][:extends],
        [65, 300, 80][:extends],
        row_slots,
        lens,
        values,
        prefix,
        e,
        prompt,
        last,
        pos,
        seqs,
        ids,
        mrope,
        writable,
        total,
        7,
        6,
        admission=admission,
        token_ids=pair,
    )
    assert last.cpu().tolist() == [2, 33, 35]
    req = row_slots[2]
    assert row_slots[0, 0].item() == 2
    assert row_slots[1].cpu().tolist() == [1, 2, 3, 6, 6]
    assert e[:extends].cpu().tolist() == [3, 31, 2][:extends]
    assert prefix[:extends].cpu().tolist() == [62, 210, 78][:extends]
    assert prompt[:extends].cpu().tolist() == [65, 300, 80][:extends]
    starts = [62, 210, 78] if extends == 3 else [62, 5, 7]
    assert pos.cpu().tolist() == [
        a + i for a, c in zip(starts, [3, 31, 2], strict=True) for i in range(c)
    ] + [0] * (capacity - total)
    if bind:
        assert raw[:pc].tolist() == list(range(pc))
        assert shifted[:pc].tolist() == list(range(-pc, 0))
        assert raw[pc:].tolist() == [-4] * (capacity - pc)
        assert rebound.tolist() == [1, 0]
        assert stops[1].tolist() == [7, 11] + [-1] * 7
        assert stops[0].tolist() == [-1] * 9 and stops[2].tolist() == [77] * 9
        assert limits.tolist() == [12, 24, 77]
        assert (
            ready.tolist()
            == stopped.tolist()
            == ([True, True, False] if extends == 1 else [False] * 3)
        )
        assert seed.tolist() == [not x for x in ready.tolist()]
        assert tail.tolist() == [([0] * 3 if x else [-1] * 3) for x in ready.tolist()]
        assert seqs.tolist() == (
            [65, 36, 9, 1, 1] if extends == 1 else [65, 241, 80, 1, 1]
        )
    else:
        assert rebound is None
        assert seqs.cpu().tolist() == [12, 36, 9, 1, 1]
    assert writable.cpu().tolist() == [2, 1, 0, 7, 7]
    assert req.cpu().tolist() == [2, 1, 0, 0, 0]
    assert ids.cpu().tolist() == [8] * total + [1] * (capacity - total)
    assert lens.cpu().tolist() == [3, 31, 2] + [0] * 77
    assert mrope.cpu().tolist() == [[-2] * total + [0] * (capacity - total)] * 3


def test_clear_page_groups_preserves_other_fields():
    import numpy as np
    from tokenspeed_kernel.ops.kvcache import zero_page_groups

    arena = torch.full((300_000,), 19, device="npu", dtype=torch.uint8)
    expected = arena.cpu()
    groups = []
    for pages, fields in [
        ([1, 3], [(2500, 42000, 193), (5000, 42000, 17287)]),
        ([0, 2], [(180000, 36000, 49)]),
    ]:
        groups.append(
            (
                np.array(pages, dtype=np.int32),
                torch.tensor(fields, dtype=torch.int64, device="npu"),
                max(x[2] for x in fields),
            )
        )
        for page in pages:
            for offset, stride, size in fields:
                expected[offset + stride * page : offset + stride * page + size] = 0
    zero_page_groups(arena, groups)
    torch.testing.assert_close(arena.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "counts,prefixes", [([0, 259, 7], [2, 5, 3]), ([7, 3, 3], [3]), ([], [])]
)
def test_prefill_addresses_varlen(counts, prefixes):
    from tokenspeed_kernel.ops.attention.dsv41 import prefill_addresses

    lengths = [12, 2, 7][: len(counts)]
    seqs = torch.tensor(lengths, device="npu", dtype=torch.int32)
    floors = [v + 1 for v in prefixes]
    table = (torch.arange(len(counts) * 134).reshape(len(counts), 134) % 7).int()
    tail = table.to("npu")
    swa = tail[:, ::2]
    rs = torch.tensor(
        [i for i, n in enumerate(counts) for _ in range(n)], dtype=torch.int64
    )
    starts = prefixes + [max(x - 3, 0) for x in lengths[len(prefixes) :]]
    ps = torch.tensor(
        [p + i for p, n in zip(starts, counts, strict=True) for i in range(n)],
        dtype=torch.int64,
    )
    ref = torch_dsv41_compressor_pairs(ps, rs, table, 5)
    out = tuple(torch.empty_like(t, device="npu") for t in ref)
    keeps = [min(n, 3) for n in counts]
    p, r, w, f, kept = prefill_addresses(
        counts, prefixes, floors, seqs, 3, tail, swa, 5, 5, out, keeps
    )
    torch.testing.assert_close(p.cpu(), ps, rtol=0, atol=0)
    torch.testing.assert_close(r.cpu(), rs, rtol=0, atol=0)
    assert f.cpu().tolist() == floors + [0] * (len(counts) - len(floors))
    torch.testing.assert_close(
        w.cpu(), bounded_group_slots(ps, rs, table[:, ::2], 64, 1, 1, 5), rtol=0, atol=0
    )
    for got, want in zip(out, ref, strict=True):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
    tail_rows = [
        i
        for offset, n, k in zip(
            [sum(counts[:i]) for i in range(len(counts))], counts, keeps, strict=True
        )
        for i in range(offset + n - k, offset + n)
    ]
    kept_rows = torch.tensor(tail_rows, dtype=torch.int64)
    assert torch.equal(
        kept.cpu(),
        torch.stack((kept_rows, ps[kept_rows], rs[kept_rows], w.cpu()[kept_rows])),
    )


def test_prefill_addresses_large_plan_offset():
    from tokenspeed_kernel.ops.attention.dsv41.triton import _prefill_addresses

    # The last input plane starts past INT32_MAX. Execute only the first tile
    # and initialize just the entries its binary search and address loads read.
    requests = (1 << 29) + 1
    plan = torch.empty(4 * requests + 1, dtype=torch.int64, device="npu")
    hi = requests
    while hi:
        hi //= 2
        plan[hi] = 1
    plan[requests] = 1
    plan[2 * requests] = 3
    plan[4 * requests] = 1
    table = torch.ones((1, 2), dtype=torch.int32, device="npu")
    outputs = torch.empty((9, 1), dtype=torch.int64, device="npu")
    kept = torch.full((4, 1), -1, dtype=torch.int64, device="npu")
    _prefill_addresses[(1,)](
        plan,
        table,
        table,
        table,
        *outputs.unbind(),
        kept,
        1,
        requests,
        1,
        2,
        1,
        2,
        2,
        1,
        2,
        3,
        3,
        1,
        256,
    )
    assert kept.flatten().cpu().tolist() == [0, 3, 0, 67]


@pytest.mark.parametrize(
    "rows,width,streams", [(0, 123, 4), (3, 17, 2), (7, 5120, 4), (2, 8201, 3)]
)
def test_embedding_residual_init(rows, width, streams):
    from tokenspeed_kernel.ops.residual import mhc_init

    original = (
        torch.arange(rows * width * 2, dtype=torch.float32)
        .view(rows, width * 2)
        .to(dtype=torch.bfloat16)
    )
    hidden = original.to("npu")[:, ::2]
    residual, mix = mhc_init(hidden, streams)
    expect = original[:, ::2, None].transpose(1, 2).expand(rows, streams, width)
    torch.testing.assert_close(residual.cpu(), expect, rtol=0, atol=0)
    assert mix.cpu().tolist() == [[1.0] + [0.0] * (streams - 1)] * rows


def test_prefill_workspace_writes_rope_positions():
    from tokenspeed_kernel.ops.attention.dsv41 import prefill_workspace_rows

    requests = torch.tensor([1, 1, 3], device="npu")
    spans = torch.tensor([[0, 0, 2, 1, 0], [0] * 5, [2, 1, 3, 0, 0]], device="npu")
    pos = torch.tensor([[-1, 5], [33, 5], [1_048_575, 5]], device="npu")[:, 0]
    out = torch.empty(3, dtype=torch.int32, device="npu")
    actual = prefill_workspace_rows(requests, spans, 1, 4, 1, 4, rope_io=(pos, out))
    expected = prefill_workspace_rows(requests.cpu(), spans.cpu(), 1, 4, 1, 4)
    for x, y in zip(actual, expected, strict=True):
        assert torch.equal(x.cpu(), y)
    assert out.tolist() == [0, 33, 1_048_575]


@pytest.mark.parametrize("width", [64, 192, 256, 1088])
@pytest.mark.parametrize("stride", [1, 2])
def test_native_engram_fetch_masks_and_owns_rows(width, stride):
    from tokenspeed_kernel_npu.ops.engram import _prepare_fetch_ids, _store_fetch_output

    raw = torch.tensor([[-1, 1, 0, 4, 5, 2], [2, 1, 3, 4, -7, 0]], dtype=torch.int64)
    ids = raw.to("npu")[:, ::2]
    valid = (raw[:, ::2] >= 0) & (raw[:, ::2] < 4)
    assert torch.equal(
        _prepare_fetch_ids(ids, 4).cpu()[0], raw[:, ::2].masked_fill(~valid, 0).int()
    )
    bs, cols = ids.shape
    a = torch.arange(bs * cols * width).reshape(bs, cols, width).byte()
    b = torch.arange(bs * cols * (width // 64)).reshape(bs, cols, width // 64).short()
    data = torch.empty((bs, cols, width * stride), dtype=a.dtype, device="npu")[
        ..., ::stride
    ]
    scale = torch.empty((bs, cols, width // 64 * stride), dtype=b.dtype, device="npu")[
        ..., ::stride
    ]
    data.copy_(a)
    scale.copy_(b)
    out = torch.empty(a.shape, dtype=a.dtype, device="npu")
    sf = torch.empty(b.shape, dtype=b.dtype, device="npu")
    _store_fetch_output(ids, 4, data.view(torch.float8_e4m3fn), scale, out, sf)
    data.zero_()
    scale.zero_()
    assert torch.equal(out.cpu(), a.masked_fill(~valid[..., None], 0))
    assert torch.equal(sf.cpu(), b.masked_fill(~valid[..., None], 0x7F7F))


def test_first_stream_fp8_matches_initial_mix():
    from tokenspeed_kernel.ops.quantization import rmsnorm_quantize_fp8_group32
    from tokenspeed_kernel.ops.residual import mhc_apply_pre_quantize_fp8

    residual = torch.randn(19, 4, 5120, device="npu", dtype=torch.bfloat16)
    mix = torch.zeros((19, 4), device="npu")
    mix[:, 0] = 1
    weight = torch.ones(5120, device="npu", dtype=torch.bfloat16)
    ref = mhc_apply_pre_quantize_fp8(
        residual, mix, weight, 1e-6, scale_layout="canonical"
    )
    got = rmsnorm_quantize_fp8_group32(
        residual[:, 0],
        weight,
        1e-6,
        scale_layout="packed_int16",
        return_normalized=True,
        override=None,
        solution=None,
    )
    assert torch.equal(ref[0].cpu(), got[0].cpu())
    assert torch.equal(ref[1].view(torch.uint8).cpu(), got[1].view(torch.uint8).cpu())
    assert torch.equal(ref[2].cpu(), got[2].cpu().contiguous().view(torch.uint8))


@pytest.mark.parametrize("width,streams", [(15, 3), (5120, 4)])
def test_bounded_embedding_gathers_into_mhc(width, streams):
    from tokenspeed_kernel.ops.residual import mhc_embedding

    t = torch.randn(9, width * 2, dtype=torch.bfloat16, device="npu")[:, ::2]
    ids = torch.tensor([[-2, 900], [0, 1], [3, 1], [8, 1], [12, 1]], device="npu")[:, 0]
    y, mix = mhc_embedding(t, ids, streams, 8)
    ref = t.cpu()[ids.cpu().clamp(0, 7)].unsqueeze(1).expand(-1, streams, -1)
    assert torch.equal(y.cpu(), ref)
    assert mix.tolist() == [[1.0] + [0.0] * (streams - 1)] * ids.numel()


@pytest.mark.parametrize(
    "counts,accepted,extends,prefills,width",
    [
        ([2, 5, 3, 2, 1], [1, 1, 1, 0, 1], 5, 3, 1),
        ([2, 5, 3, 3, 3], [1, 0, 0, 2, 1], 2, 1, 3),
        ([3, 3, 3, 3, 3], [3, 1, 0, 2, 2], 0, 0, 3),
    ],
)
def test_ngram_commit_and_next_round_inputs(counts, accepted, extends, prefills, width):
    from tokenspeed_kernel.ops.metadata.ngram import (
        NGramNextInputs,
        commit_ngram_inputs,
    )

    slots = torch.tensor([4, 3, 2, 0, 5])
    n = len(counts)
    total = sum(counts)
    lengths = torch.tensor(counts, dtype=torch.int32)
    accept = torch.tensor(accepted, dtype=torch.int32)
    ids = torch.arange(total, dtype=torch.int32) + 43
    past = torch.arange(total * 3).reshape(total, 3) + 70
    mask = torch.arange(total) % 3 != 0
    prefix = torch.arange(n * 3).reshape(n, 3) + 90
    emitted = torch.arange(prefills + (n - extends) * width, dtype=torch.int64) + 101

    def args(device):
        return [x.to(device) for x in (slots, lengths, accept, ids, past, mask, prefix)]

    def outputs(device):
        return (
            torch.full((6, 3), -1, device=device),
            torch.ones(6, device=device, dtype=torch.bool),
            torch.full((6,), 7, device=device, dtype=torch.int32),
            torch.full((6, width + 2), -8, device=device, dtype=torch.int32),
        )

    ref = outputs("cpu")
    got = outputs("npu")
    inputs = args("npu")
    sampled = emitted.to("npu")
    layout = NGramNextInputs(sampled, got[3], prefills, n - extends, width)

    def invoke():
        commit_ngram_inputs(*inputs, *got[:3], extends, 5, next_inputs=layout)

    invoke()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        invoke()
    for change in (0, 11):
        args_cpu = args("cpu")
        args_cpu[3] = ids + change
        inputs[3].copy_(args_cpu[3])
        sampled.copy_(emitted + change)
        for dst, initial in zip(got, outputs("cpu"), strict=True):
            dst.copy_(initial)
        ref = outputs("cpu")
        commit_ngram_inputs(*args_cpu, *ref[:3], extends, 5)
        for r, slot in enumerate(slots.tolist()):
            if slot == 5:
                continue
            if r < prefills:
                ref[3][slot, 0] = emitted[r] + change
            if r >= extends:
                start = prefills + (r - extends) * width
                ref[3][slot, :width] = emitted[start : start + width] + change
        g.replay()
        for a, b in zip(got, ref, strict=True):
            torch.testing.assert_close(a.cpu(), b, atol=0, rtol=0)
