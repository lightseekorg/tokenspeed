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

"""GFX950 KPool decode selection: balanced page runs, top-k and expansion.

The scorer splits each request's index pages into runs of one batch-wide
length, never across requests, and scores each page once for all of its
request's rows.
These tests check every row's pool scores against an FP64 oracle over ragged
batches, that nothing is written past a row's visible pools, that scores do
not depend on the program count or on how requests split into runs, that
context splits partition a request's pools, the far end of a cache plane (also
split over programs) and of a logits buffer past 2**31 bytes,
the public selection against the PyTorch reference across every top-k plan,
and that per-batch values never recompile a kernel.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the Gluon KPool decode selection",
        allow_module_level=True,
    )

from tokenspeed_kernel.numerics.torch.attention.kpool import (  # isort: skip
    torch_kpool_select,
)
from tokenspeed_kernel.ops.attention.kpool import kpool_decode_topk  # isort: skip
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # isort: skip
    kpool_decode,
    sparse_mla,
)

_DEVICE = "cuda"
_POOL = 4
_PAGE = 16
_KV_PAGE = _POOL * _PAGE
_HEADS = 32
_DIM = 128
_PAGE_BYTES = _PAGE * (_DIM + 4)
# The GLM-5.3-Flash TP4 arena's index page stride: pages are padded.
_PAGE_STRIDE = 23296
_TOPK = 512
_SCALE = _DIM**-0.5 * _HEADS**-0.5


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device=_DEVICE)
    generator.manual_seed(seed)
    return generator


def _fill_pages(pages: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Fill ``[pages, >= _PAGE_BYTES]`` uint8 pages with FP8 pooled keys and
    FP32 scales two decades apart; return the dequantized FP32 keys."""
    num_pages = pages.shape[0]
    keys = torch.randn(
        (num_pages * _PAGE, _DIM),
        device=_DEVICE,
        dtype=torch.float32,
        generator=generator,
    )
    keys *= torch.exp(
        2.3 * torch.rand((keys.shape[0], 1), device=_DEVICE, generator=generator)
    )
    scales = keys.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-10) / 448.0
    codes = (keys / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    pages[:, : _PAGE * _DIM] = codes.view(torch.uint8).reshape(num_pages, -1)
    pages[:, _PAGE * _DIM : _PAGE_BYTES] = (
        scales.reshape(num_pages, _PAGE).contiguous().view(torch.uint8)
    )
    return codes.float() * scales


def _plane(num_pages: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """A page-planar plane with the arena's padded stride and its keys."""
    backing = torch.zeros((num_pages, _PAGE_STRIDE), device=_DEVICE, dtype=torch.uint8)
    keys = _fill_pages(backing[:, :_PAGE_BYTES], generator)
    return backing[:, :_PAGE_BYTES], keys


def _query(tokens: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(
        (tokens, _HEADS, _DIM), device=_DEVICE, dtype=torch.float32, generator=generator
    ).to(torch.bfloat16)


def _weights(tokens: int, generator: torch.Generator, dtype=torch.bfloat16):
    """Signed head weights in a row-padded view, like the fused projection."""
    backing = torch.empty((tokens, _DIM + _HEADS), device=_DEVICE, dtype=dtype)
    weights = backing[:, _DIM:]
    weights.copy_(torch.randn((tokens, _HEADS), device=_DEVICE, generator=generator))
    return weights


def _block_table(
    seq_lens: list[int], width: int, num_pages: int, generator: torch.Generator
) -> torch.Tensor:
    """Distinct shuffled pages for each request's pools, the rest page 0."""
    table = torch.zeros((len(seq_lens), width), device=_DEVICE, dtype=torch.int32)
    order = torch.randperm(num_pages, device=_DEVICE, generator=generator)
    used = 0
    for request, length in enumerate(seq_lens):
        pages = -(-length // _KV_PAGE)
        table[request, :pages] = order[used : used + pages].to(torch.int32)
        used += pages
    return table


def _num_pages(seq_lens: list[int]) -> int:
    return sum(-(-n // _KV_PAGE) for n in seq_lens) + 3


def _expected_scores(q, weights, keys, table, request, begin, end):
    """FP64 scores of pools ``[begin, end)`` and the magnitude every FP32
    partial sum rounds against."""
    pools = torch.arange(begin, end, device=_DEVICE)
    slots = table[request, pools // _PAGE].long() * _PAGE + pools % _PAGE
    k = keys[slots].double()
    head_scores = torch.relu(q.double() @ k.T)
    scores = (head_scores * weights.double()[:, None]).sum(0) * _SCALE
    magnitude = ((q.double().abs() @ k.abs().T) * weights.double().abs()[:, None]).sum(
        0
    ) * _SCALE
    return scores, magnitude


def _assert_scores(actual: torch.Tensor, expected) -> None:
    scores, magnitude = expected
    # FP32 sums of exact BF16 x FP8 products: only the summation order differs.
    error = (actual.double() - scores).abs()
    assert (error <= 1.0e-5 * magnitude + 1.0e-30).all(), (
        error.max().item(),
        magnitude.max().item(),
    )


def _launch_scorer(
    q,
    weights,
    plane,
    seq_lens,
    table,
    logits,
    row_pools,
    q_len,
    max_pools,
    *,
    programs=None,
    split=(0, 1),
):
    if programs is None:
        kpool_decode.launch_gluon_kpool_decode_logits_gfx950(
            q,
            plane,
            weights,
            seq_lens,
            table,
            pool_size=_POOL,
            page_size=_PAGE,
            softmax_scale=_SCALE,
            q_len_per_req=q_len,
            max_pools=max_pools,
            split_index=split[0],
            split_count=split[1],
            logits=logits,
            row_pools=row_pools,
            warm_variants=False,
        )
        return
    rows = kpool_decode._next_power_of_two(q_len)
    shape = kpool_decode._scorer_shape(rows)
    kpool_decode.gluon_kpool_decode_topk_gfx950[(programs,)](
        q,
        plane.view(torch.float8_e4m3fn),
        plane.view(torch.float32),
        weights,
        seq_lens,
        table,
        logits,
        row_pools,
        seq_lens.numel(),
        *q.stride(),
        *weights.stride(),
        table.stride(0),
        logits.stride(0),
        _SCALE,
        max_pools,
        q_len,
        split[0],
        split[1],
        PAGE_SIZE=_PAGE,
        PAGE_STRIDE_BYTES=plane.stride(0),
        POOL_SIZE=_POOL,
        HEAD_DIM=_DIM,
        ROWS=rows,
        WARPS_M=shape.warps_m,
        WARPS_N=shape.warps_n,
        TILE_PAGES=kpool_decode._TILE_KEYS // _PAGE,
        NUM_STAGES=kpool_decode._NUM_STAGES,
        RUN_PAGES=kpool_decode._RUN_PAGES,
        BATCH_PAD=max(64, kpool_decode._next_power_of_two(seq_lens.numel())),
        USE_BUFFER_STORE=True,
        num_warps=shape.warps_m * shape.warps_n,
        waves_per_eu=2,
    )


def _row_visible(seq_len: int, q_len: int, j: int, max_pools: int) -> int:
    return min(max(seq_len - (q_len - 1) + j, 0) // _POOL, max_pools)


@pytest.mark.parametrize("q_len", (1, 3, 4, 6, 8))
@pytest.mark.parametrize("weight_dtype", (torch.bfloat16, torch.float32))
def test_scores_ragged_requests_split_over_programs(q_len, weight_dtype) -> None:
    generator = _generator(10 * q_len + int(weight_dtype == torch.float32))
    # Empty, under one pool, under one page, short of top-k, page-aligned, a
    # partial last page and long requests; 7 programs make runs end inside
    # requests and cross into the next one.
    seq_lens_list = [0, 3, 37, 1500, 4096, 9000 + q_len, 70001, 5]
    plane, keys = _plane(_num_pages(seq_lens_list), generator)
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    width = 1200
    table = _block_table(seq_lens_list, width, plane.shape[0], generator)
    tokens = len(seq_lens_list) * q_len
    q = _query(tokens, generator)
    weights = _weights(tokens, generator, weight_dtype)
    max_pools = width * _PAGE
    logits = torch.full((tokens, max_pools), float("nan"), device=_DEVICE)
    row_pools = torch.full((tokens,), -1, device=_DEVICE, dtype=torch.int32)

    _launch_scorer(
        q,
        weights,
        plane,
        seq_lens,
        table,
        logits,
        row_pools,
        q_len,
        max_pools,
        programs=7,
    )
    torch.cuda.synchronize()

    for request, length in enumerate(seq_lens_list):
        for j in range(q_len):
            row = request * q_len + j
            end = _row_visible(length, q_len, j, max_pools)
            assert row_pools[row].item() == end
            expected = _expected_scores(
                q[row], weights[row], keys, table, request, 0, end
            )
            _assert_scores(logits[row, :end], expected)
            # Nothing past the row's visible pools, not even its page's tail.
            assert logits[row, end:].isnan().all(), f"row {row} wrote past {end}"


def test_scores_do_not_depend_on_the_program_count() -> None:
    generator = _generator(77)
    # One program's run spans more pages than its page-id buffer holds.
    seq_lens_list = [5000, 700, 160000]
    plane, _ = _plane(_num_pages(seq_lens_list), generator)
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    table = _block_table(seq_lens_list, 3000, plane.shape[0], generator)
    q_len = 4
    q = _query(len(seq_lens_list) * q_len, generator)
    weights = _weights(q.shape[0], generator)
    max_pools = 3000 * _PAGE
    results = []
    for programs in (1, 5, 64, 512):
        logits = torch.zeros((q.shape[0], max_pools), device=_DEVICE)
        row_pools = torch.empty(q.shape[0], device=_DEVICE, dtype=torch.int32)
        _launch_scorer(
            q,
            weights,
            plane,
            seq_lens,
            table,
            logits,
            row_pools,
            q_len,
            max_pools,
            programs=programs,
        )
        results.append(logits)
    for other in results[1:]:
        assert torch.equal(results[0], other)


@pytest.mark.parametrize("q_len", (1, 6))
def test_scores_do_not_depend_on_the_request_runs(q_len) -> None:
    # Programs take runs of whole tiles that never cross a request, so the
    # grid decides how each request's pages split: from fewer programs than
    # nonempty requests (programs stride over one run a request) to several
    # programs a request, every split scores each pool to the same bits, and
    # those bits are the oracle's scores.
    generator = _generator(400 + q_len)
    seq_lens_list = [0, 9000, 3, 70001, 1, 640, 0, 33333, _KV_PAGE * 16 + 5]
    plane, keys = _plane(_num_pages(seq_lens_list), generator)
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    width = 1200
    table = _block_table(seq_lens_list, width, plane.shape[0], generator)
    tokens = len(seq_lens_list) * q_len
    q = _query(tokens, generator)
    weights = _weights(tokens, generator)
    max_pools = width * _PAGE
    results = []
    for programs in (1, 2, 5, 7, 64, 256, 512):
        logits = torch.full((tokens, max_pools), float("nan"), device=_DEVICE)
        row_pools = torch.empty(tokens, device=_DEVICE, dtype=torch.int32)
        _launch_scorer(
            q,
            weights,
            plane,
            seq_lens,
            table,
            logits,
            row_pools,
            q_len,
            max_pools,
            programs=programs,
        )
        results.append(logits)
    torch.cuda.synchronize()
    for other in results[1:]:
        assert torch.equal(results[0].isnan(), other.isnan())
        assert torch.equal(results[0].nan_to_num(), other.nan_to_num())
    for request, length in enumerate(seq_lens_list):
        for j in range(q_len):
            row = request * q_len + j
            end = _row_visible(length, q_len, j, max_pools)
            expected = _expected_scores(
                q[row], weights[row], keys, table, request, 0, end
            )
            _assert_scores(results[0][row, :end], expected)
            assert results[0][row, end:].isnan().all()


@pytest.mark.parametrize("split_count", (2, 3, 4))
def test_parts_partition_each_request(split_count: int) -> None:
    # Part p scores index pages p, p + n, ...: its pools, in order, are a
    # strided selection of the whole row's columns, and its visible ones a
    # prefix of them.
    generator = _generator(31 + split_count)
    seq_lens_list = [9000, 63, 33000, 1030, 0]
    plane, _ = _plane(_num_pages(seq_lens_list), generator)
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    width = 600
    table = _block_table(seq_lens_list, width, plane.shape[0], generator)
    q_len = 4
    tokens = len(seq_lens_list) * q_len
    q = _query(tokens, generator)
    weights = _weights(tokens, generator)
    # A bound below the longest request clamps its pools.
    max_pools = 8000
    full = torch.full((tokens, max_pools), float("nan"), device=_DEVICE)
    full_pools = torch.empty(tokens, device=_DEVICE, dtype=torch.int32)
    _launch_scorer(
        q, weights, plane, seq_lens, table, full, full_pools, q_len, max_pools
    )
    torch.cuda.synchronize()
    covered = torch.zeros((tokens, max_pools), dtype=torch.int32, device=_DEVICE)
    all_pools = torch.arange(max_pools, device=_DEVICE)
    for split in range(split_count):
        logits = torch.full((tokens, max_pools), float("nan"), device=_DEVICE)
        row_pools = torch.empty(tokens, device=_DEVICE, dtype=torch.int32)
        _launch_scorer(
            q,
            weights,
            plane,
            seq_lens,
            table,
            logits,
            row_pools,
            q_len,
            max_pools,
            split=(split, split_count),
        )
        torch.cuda.synchronize()
        mine = all_pools[(all_pools // _PAGE) % split_count == split]
        for row in range(tokens):
            visible = int(full_pools[row])
            part = mine[mine < visible]
            count = part.numel()
            assert row_pools[row].item() == count
            assert torch.equal(logits[row, :count], full[row, part])
            assert logits[row, count:].isnan().all()
            covered[row, part] += 1
    # The parts cover every visible pool of every row once.
    for row in range(tokens):
        visible = int(full_pools[row])
        assert (covered[row, :visible] == 1).all()
        assert (covered[row, visible:] == 0).all()


def test_reads_pages_past_two_gigabytes() -> None:
    # The plane's last pages start past 2**31 bytes; only they are scored.
    generator = _generator(91)
    num_pages = (1 << 31) // _PAGE_STRIDE + 3
    backing = torch.empty((num_pages, _PAGE_STRIDE), device=_DEVICE, dtype=torch.uint8)
    plane = backing[:, :_PAGE_BYTES]
    far_keys = _fill_pages(plane[num_pages - 3 :], generator)
    keys = torch.zeros((num_pages * _PAGE, _DIM), device=_DEVICE)
    keys[(num_pages - 3) * _PAGE :] = far_keys
    seq_lens = torch.tensor([3 * _KV_PAGE - 5], device=_DEVICE, dtype=torch.int32)
    table = torch.tensor(
        [[num_pages - 1, num_pages - 3, num_pages - 2]],
        device=_DEVICE,
        dtype=torch.int32,
    )
    q = _query(2, generator)
    weights = _weights(2, generator)
    max_pools = 3 * _PAGE
    logits = torch.full((2, max_pools), float("nan"), device=_DEVICE)
    row_pools = torch.empty(2, device=_DEVICE, dtype=torch.int32)

    _launch_scorer(q, weights, plane, seq_lens, table, logits, row_pools, 2, max_pools)
    torch.cuda.synchronize()

    for j in range(2):
        end = _row_visible(3 * _KV_PAGE - 5, 2, j, max_pools)
        expected = _expected_scores(q[j], weights[j], keys, table, 0, 0, end)
        _assert_scores(logits[j, :end], expected)


def test_requests_split_over_programs_read_pages_past_two_gigabytes() -> None:
    # Three six-row requests whose pages all start past 2**31 bytes, each
    # split into runs over several programs (the GLM-5.3-Flash verify shape).
    generator = _generator(95)
    seq_lens_list = [12 * _KV_PAGE - 5, 11 * _KV_PAGE, 7 * _KV_PAGE + 3]
    far = sum(-(-n // _KV_PAGE) for n in seq_lens_list)
    num_pages = (1 << 31) // _PAGE_STRIDE + far
    backing = torch.empty((num_pages, _PAGE_STRIDE), device=_DEVICE, dtype=torch.uint8)
    plane = backing[:, :_PAGE_BYTES]
    first = num_pages - far
    far_keys = _fill_pages(plane[first:], generator)
    local_table = _block_table(seq_lens_list, 12, far, generator)
    table = local_table + first
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    q_len = 6
    tokens = len(seq_lens_list) * q_len
    q = _query(tokens, generator)
    weights = _weights(tokens, generator)
    max_pools = 12 * _PAGE
    logits = torch.full((tokens, max_pools), float("nan"), device=_DEVICE)
    row_pools = torch.empty(tokens, device=_DEVICE, dtype=torch.int32)

    _launch_scorer(
        q,
        weights,
        plane,
        seq_lens,
        table,
        logits,
        row_pools,
        q_len,
        max_pools,
        programs=9,
    )
    torch.cuda.synchronize()

    for request, length in enumerate(seq_lens_list):
        for j in range(q_len):
            row = request * q_len + j
            end = _row_visible(length, q_len, j, max_pools)
            expected = _expected_scores(
                q[row], weights[row], far_keys, local_table, request, 0, end
            )
            _assert_scores(logits[row, :end], expected)
            assert logits[row, end:].isnan().all()


def test_writes_logits_past_two_gigabytes() -> None:
    # Eight rows of a static width whose last rows start past 2**31 bytes take
    # 64-bit stores; each row writes only its few visible pools.
    generator = _generator(93)
    seq_lens_list = [700]
    plane, keys = _plane(_num_pages(seq_lens_list), generator)
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    table = _block_table(seq_lens_list, 16, plane.shape[0], generator)
    q_len = 8
    q = _query(q_len, generator)
    weights = _weights(q_len, generator)
    max_pools = (1 << 31) // 4 // 6
    logits = torch.empty((q_len, max_pools), device=_DEVICE)
    assert logits.stride(0) * 4 * (q_len - 1) > 1 << 31
    for j in range(q_len):
        logits[j, :256] = float("nan")
    row_pools = torch.empty(q_len, device=_DEVICE, dtype=torch.int32)

    _launch_scorer(
        q, weights, plane, seq_lens, table, logits, row_pools, q_len, max_pools
    )
    torch.cuda.synchronize()

    for j in range(q_len):
        end = _row_visible(700, q_len, j, max_pools)
        expected = _expected_scores(q[j], weights[j], keys, table, 0, 0, end)
        _assert_scores(logits[j, :end], expected)
        assert logits[j, end:256].isnan().all()


def _selection_inputs(seq_lens_list, q_len, seed, table_width):
    generator = _generator(seed)
    plane, keys = _plane(_num_pages(seq_lens_list), generator)
    table = _block_table(seq_lens_list, table_width, plane.shape[0], generator)
    tokens = len(seq_lens_list) * q_len
    return dict(
        plane=plane,
        keys=keys,
        table=table,
        seq_lens=torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32),
        q=_query(tokens, generator),
        weights=_weights(tokens, generator),
    )


def _select(inputs, q_len, max_seq_len):
    tokens = inputs["q"].shape[0]
    out = torch.full(
        (tokens, _TOPK * _POOL + _POOL - 1), -7, device=_DEVICE, dtype=torch.int32
    )
    lens_out = torch.full((tokens,), -7, device=_DEVICE, dtype=torch.int32)
    return kpool_decode_topk(
        inputs["q"],
        inputs["plane"],
        inputs["weights"],
        inputs["seq_lens"],
        inputs["table"],
        inputs["table"],
        pool_size=_POOL,
        page_size=_PAGE,
        kv_page_size=_KV_PAGE,
        topk_pools=_TOPK,
        softmax_scale=_SCALE,
        q_len_per_req=q_len,
        max_seq_len=max_seq_len,
        out=out,
        lens_out=lens_out,
    )


def _assert_matches_reference(inputs, q_len, actual) -> None:
    tokens = inputs["q"].shape[0]
    rows = torch.arange(tokens, device=_DEVICE, dtype=torch.int32)
    req_ids = rows // q_len
    causal = (
        inputs["seq_lens"].index_select(0, req_ids) - (q_len - 1) + rows % q_len
    ).clamp_min(0)
    expected = torch_kpool_select(
        inputs["q"],
        inputs["keys"],
        inputs["weights"].float(),
        causal,
        req_ids,
        inputs["table"],
        inputs["table"],
        topk=_TOPK,
        pool_size=_POOL,
        index_page_size=_PAGE,
        kv_page_size=_KV_PAGE,
        scale=_SCALE,
        apply_relu=True,
    )
    out, lens = actual
    assert torch.equal(lens, expected[1])
    for row, length in enumerate(lens.tolist()):
        assert (out[row, length:] == -1).all()
        got = out[row, :length].tolist()
        assert len(set(got)) == length
        want = expected[0][row, :length].tolist()
        if sorted(got) == sorted(want):
            continue
        # Different picks only among scores tied with the k-th to FP32 rounding.
        request = row // q_len
        pools = int(causal[row]) // _POOL
        scores, magnitude = _expected_scores(
            inputs["q"][row],
            inputs["weights"][row],
            inputs["keys"],
            inputs["table"],
            request,
            0,
            pools,
        )
        kth = scores.topk(_TOPK).values[-1]
        page_of = {
            int(inputs["table"][request, p]): p for p in range(-(-pools // _PAGE))
        }
        picked = torch.tensor(
            [
                page_of[s // _KV_PAGE] * _PAGE + (s % _KV_PAGE) // _POOL
                for s in got[: _TOPK * _POOL : _POOL]
            ],
            device=_DEVICE,
        )
        assert (scores[picked] >= kth - 1.0e-5 * magnitude[picked]).all(), row


@pytest.mark.parametrize(
    ("q_len", "seq_lens_list"),
    (
        # Up to 32 rows (the two-kernel top-k): rows of at most top-k pools,
        # exactly top-k, top-k + 1, tails and long rows.
        (4, [2051, 2052, 2055, 70003]),
        (1, [3, 120001, 2048, 2052, 9999]),
        (4, [40000, 7, 90000, 2100, 31000]),
        (6, [8193, 55555, 2050]),
        # More rows (one workgroup a row).
        (8, [20000, 3000, 70001, 4, 12000]),
        (4, [9000 + 1310 * r for r in range(12)]),
    ),
)
def test_selection_matches_reference(q_len, seq_lens_list) -> None:
    inputs = _selection_inputs(seq_lens_list, q_len, sum(seq_lens_list) % 997, 2000)
    max_seq_len = 2000 * _KV_PAGE
    actual = _select(inputs, q_len, max_seq_len)
    torch.cuda.synchronize()
    _assert_matches_reference(inputs, q_len, actual)


def test_selection_of_crowded_scores() -> None:
    # Most pooled keys are zero, so their scores tie at zero across the k-th
    # place: 600 pools of the two requests score otherwise, and the rest of
    # each top-k are tied zeros.
    seq_lens_list = [100000, 60001]
    q_len = 2
    inputs = _selection_inputs(seq_lens_list, q_len, 5, 2000)
    rows = inputs["plane"].shape[0] * _PAGE
    keep = torch.zeros(rows, dtype=torch.bool, device=_DEVICE)
    keep[torch.randperm(rows, device=_DEVICE)[:600]] = True
    key_bytes = inputs["plane"][:, : _PAGE * _DIM].unflatten(1, (_PAGE, _DIM))
    key_bytes[~keep.view(-1, _PAGE)] = 0
    inputs["keys"] = inputs["keys"] * keep[:, None]
    actual = _select(inputs, q_len, 2000 * _KV_PAGE)
    torch.cuda.synchronize()
    _assert_matches_reference(inputs, q_len, actual)


@pytest.mark.parametrize(
    ("page_size", "pool_size", "append_tail"),
    ((64, 4, True), (16, 8, True), (16, 4, False)),
)
def test_selection_matches_portable_path_on_other_geometries(
    page_size: int, pool_size: int, append_tail: bool
) -> None:
    from tokenspeed_kernel.ops.attention.kpool.triton import (
        triton_dense_kpool_decode_topk,
    )

    generator = _generator(page_size + pool_size + int(append_tail))
    kv_page = page_size * pool_size
    seq_lens_list = [70003, 2060, 9001]
    q_len = 4
    num_pages = sum(-(-n // kv_page) for n in seq_lens_list) + 2
    page_bytes = page_size * (_DIM + 4)
    backing = torch.zeros(
        (num_pages, page_bytes + 64), device=_DEVICE, dtype=torch.uint8
    )
    keys = torch.randn(
        (num_pages * page_size, _DIM), device=_DEVICE, generator=generator
    )
    scales = keys.abs().amax(dim=-1, keepdim=True) / 448.0
    codes = (keys / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    backing[:, : page_size * _DIM] = codes.view(torch.uint8).reshape(num_pages, -1)
    backing[:, page_size * _DIM : page_bytes] = (
        scales.reshape(num_pages, page_size).contiguous().view(torch.uint8)
    )
    plane = backing[:, :page_bytes]
    width = max(-(-n // kv_page) for n in seq_lens_list) + 3
    table = torch.zeros((len(seq_lens_list), width), device=_DEVICE, dtype=torch.int32)
    order = torch.randperm(num_pages, device=_DEVICE, generator=generator)
    used = 0
    for request, length in enumerate(seq_lens_list):
        pages = -(-length // kv_page)
        table[request, :pages] = order[used : used + pages].to(torch.int32)
        used += pages
    tokens = len(seq_lens_list) * q_len
    q = _query(tokens, generator)
    weights = _weights(tokens, generator)
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    cols = _TOPK * pool_size + (pool_size - 1 if append_tail else 0)
    common = dict(
        pool_size=pool_size,
        page_size=page_size,
        kv_page_size=kv_page,
        topk_pools=_TOPK,
        softmax_scale=_SCALE,
        q_len_per_req=q_len,
        append_tail=append_tail,
        max_seq_len=width * kv_page,
    )
    actual = kpool_decode_topk(
        q,
        plane,
        weights,
        seq_lens,
        table,
        table,
        out=torch.full((tokens, cols), -7, device=_DEVICE, dtype=torch.int32),
        lens_out=torch.full((tokens,), -7, device=_DEVICE, dtype=torch.int32),
        **common,
    )
    expected = triton_dense_kpool_decode_topk(
        q, plane, weights, seq_lens, table, table, out=None, lens_out=None, **common
    )
    torch.cuda.synchronize()
    assert torch.equal(actual[1], expected[1])
    deq = codes.float() * scales
    for row in range(tokens):
        length = int(actual[1][row])
        got = actual[0][row, :length].tolist()
        assert (actual[0][row, length:] == -1).all()
        want = expected[0][row, :length].tolist()
        if sorted(got) == sorted(want):
            continue
        # Different picks only among scores tied with the k-th to FP32 rounding.
        request = row // q_len
        visible = seq_lens_list[request] - (q_len - 1) + row % q_len
        pools = torch.arange(visible // pool_size, device=_DEVICE)
        slots = (
            table[request, pools // page_size].long() * page_size + pools % page_size
        )
        k = deq[slots].double()
        scores = (
            torch.relu(q[row].double() @ k.T) * weights[row].double()[:, None]
        ).sum(0)
        magnitude = (
            (q[row].double().abs() @ k.abs().T) * weights[row].double().abs()[:, None]
        ).sum(0)
        kth = scores.topk(_TOPK).values[-1]
        page_of = {
            int(table[request, p]): p for p in range(-(-pools.numel() // page_size))
        }
        picked = torch.tensor(
            [
                page_of[s // kv_page] * page_size + (s % kv_page) // pool_size
                for s in got[: _TOPK * pool_size : pool_size]
            ],
            device=_DEVICE,
        )
        assert (scores[picked] >= kth - 1.0e-5 * magnitude[picked]).all(), row


def test_selection_is_registry_dispatched() -> None:
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    for q_len in (1, 4, 6):
        kernel = select_kernel(
            "attention",
            "kpool_decode_topk",
            format_signature(q=dense_tensor_format(torch.bfloat16)),
            traits={
                "q_len": q_len,
                "index_heads": _HEADS,
                "head_dim": _DIM,
                "page_size": _PAGE,
                "pool_size": _POOL,
                "topk_pools": _TOPK,
                "index_k_format": "fp8_scaled",
                "score_activation": "relu",
                "topk_layout": "global_slots",
            },
        )
        assert kernel.name == "gluon_kpool_decode_topk_gfx950"


def _topk_kernels():
    return (
        kpool_decode.gluon_kpool_decode_topk_gfx950,
        kpool_decode.gluon_kpool_decode_topk_expand_gfx950,
        sparse_mla._dsa_multi_cta_histogram_kernel,
        sparse_mla._dsa_multi_cta_select_kernel,
        sparse_mla._dsa_sampled_multi_cta_topk_kernel,
        sparse_mla._dsa_oneblock_manual_radix_topk_kernel,
    )


def test_selection_does_not_recompile_across_batches() -> None:
    table_width = 1200
    max_seq_len = table_width * _KV_PAGE

    def invoke(seq_lens_list, q_len):
        inputs = _selection_inputs(
            seq_lens_list, q_len, len(seq_lens_list), table_width
        )
        _select(inputs, q_len, max_seq_len)

    # One batch of each top-k plan's row class: the two-kernel split's narrow
    # (under 8 rows) and wide tiles, and one workgroup a row.
    invoke([3000], 4)
    invoke([3000, 70], 4)
    invoke([3000] * 10, 4)
    with assert_no_triton_compile(*_topk_kernels()):
        # Request counts and context lengths vary per batch.
        invoke([9000, 5], 4)
        invoke([70000], 4)
        invoke([40000, 1, 33333, 17], 4)
        invoke([1] * 7 + [60000], 4)
        invoke([2047 * 4 + 3] * 9, 4)
        invoke([5000 + 97 * r for r in range(48)], 4)


def test_mixed_batch_rows_select_into_workspace_slices() -> None:
    """A mixed batch's decode rows select into the forward's top-k
    workspaces from its first decode row on, whose odd row width leaves the
    slices unaligned; every offset selects the reference's pools with the
    first offset's binaries."""
    table_width = 300
    max_seq_len = table_width * _KV_PAGE
    inputs = _selection_inputs([5000, 900, 3001], 4, 7, table_width)
    tokens = inputs["q"].shape[0]
    width = _TOPK * _POOL + _POOL - 1

    def select_at(offset):
        out = torch.full(
            (offset + tokens, width), -7, device=_DEVICE, dtype=torch.int32
        )
        lens_out = torch.full((offset + tokens,), -7, device=_DEVICE, dtype=torch.int32)
        kpool_decode_topk(
            inputs["q"],
            inputs["plane"],
            inputs["weights"],
            inputs["seq_lens"],
            inputs["table"],
            inputs["table"],
            pool_size=_POOL,
            page_size=_PAGE,
            kv_page_size=_KV_PAGE,
            topk_pools=_TOPK,
            softmax_scale=_SCALE,
            q_len_per_req=4,
            max_seq_len=max_seq_len,
            out=out[offset:],
            lens_out=lens_out[offset:],
        )
        return out[offset:], lens_out[offset:]

    _assert_matches_reference(inputs, 4, select_at(0))
    with assert_no_triton_compile(*_topk_kernels()):
        for offset in (1, 2, 3, 1001):
            _assert_matches_reference(inputs, 4, select_at(offset))


def test_warmup_covers_every_query_row_bucket() -> None:
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    table_width = 300
    max_seq_len = table_width * _KV_PAGE

    def run(q_len):
        inputs = _selection_inputs([5000, 900], q_len, q_len, table_width)
        _select(inputs, q_len, max_seq_len)

    def warm():
        with kernel_warmup(enabled=True):
            run(4)

    assert_warmup_covers(
        (kpool_decode.gluon_kpool_decode_topk_gfx950,), warm, run, (1, 2, 3, 5, 8)
    )


def test_part_candidates_do_not_recompile_across_parts_and_batches() -> None:
    from tokenspeed_kernel.ops.attention.kpool import kpool_decode_select_candidates

    table_width = 1200
    max_seq_len = table_width * _KV_PAGE

    def invoke(seq_lens_list, part, num_parts):
        inputs = _selection_inputs(seq_lens_list, 4, len(seq_lens_list), table_width)
        kpool_decode_select_candidates(
            inputs["q"],
            inputs["plane"],
            inputs["weights"],
            inputs["seq_lens"],
            inputs["table"],
            part=part,
            num_parts=num_parts,
            pool_size=_POOL,
            page_size=_PAGE,
            topk_pools=_TOPK,
            softmax_scale=_SCALE,
            q_len_per_req=4,
            apply_relu=True,
            max_seq_len=max_seq_len,
        )

    # One batch of each top-k plan's row class.
    invoke([3000], 0, 4)
    invoke([3000, 70], 0, 4)
    invoke([3000] * 10, 1, 4)
    with assert_no_triton_compile(
        *_topk_kernels(), kpool_decode.gluon_kpool_decode_topk_candidates_gfx950
    ):
        # Parts, part counts, request counts and context lengths vary.
        invoke([9000, 5], 3, 4)
        invoke([70000], 1, 2)
        invoke([40000, 1, 33333, 17], 0, 4)
        invoke([5000 + 97 * r for r in range(48)], 2, 4)
