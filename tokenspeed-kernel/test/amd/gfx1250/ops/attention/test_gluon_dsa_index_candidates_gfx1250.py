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

"""Owned-page DSA index candidates on gfx1250, as the KVP decode indexer runs them."""

from __future__ import annotations

import math

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for gfx1250 Gluon DSA index candidate tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    dsa_index_candidates,
    plan_dsa_index_candidates,
)
from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (  # noqa: E402
    gather_index_candidates,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import (  # noqa: E402
    encode_index_k_scale,
    index_k_scale_dtype,
    round_index_k_scale,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (  # noqa: E402
    gluon_dsa_row_bounded_candidates_gfx1250,
    gluon_dsa_row_bounded_candidates_supported,
    gluon_dsa_row_bounded_logical_topk_gfx1250,
)

_PAGE_SIZE = 64
_HEAD_DIM = 128
_LEAF = "gluon_dsa_index_candidates_gfx1250"


def _pack_index_k_cache(index_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed FP8 Index-K pages and their dequantized keys."""
    num_slots = index_k.shape[0]
    num_pages = num_slots // _PAGE_SIZE
    row_bytes = _HEAD_DIM + 4
    page_bytes = _PAGE_SIZE * row_bytes
    packed = torch.empty(
        (num_slots, row_bytes), device=index_k.device, dtype=torch.uint8
    )
    x = index_k.float().reshape(num_slots, 1, _HEAD_DIM)
    scale = round_index_k_scale(
        x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-6) / 448.0
    )
    x_fp8 = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    flat = packed.reshape(-1)
    torch.as_strided(
        flat.view(torch.float8_e4m3fn),
        (num_pages, _PAGE_SIZE, _HEAD_DIM),
        (page_bytes, _HEAD_DIM, 1),
    ).copy_(x_fp8.reshape(num_pages, _PAGE_SIZE, _HEAD_DIM))
    torch.as_strided(
        flat.view(index_k_scale_dtype()),
        (num_pages, _PAGE_SIZE, 1),
        (page_bytes // 4, 1, 1),
        (_PAGE_SIZE * _HEAD_DIM) // 4,
    ).copy_(encode_index_k_scale(scale).reshape(num_pages, _PAGE_SIZE, 1))
    return packed, (x_fp8.float() * scale).reshape_as(index_k)


def _owned_case(
    lens: list[int],
    *,
    q_len: int,
    heads: int,
    degree: int,
    rank: int,
    q_dtype: torch.dtype,
    seed: int,
):
    """One rank's view of a KVP decode batch: page j of a request lives on
    rank ``j % degree``; foreign columns of the global-order table are -1."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    columns = max(math.ceil(length / _PAGE_SIZE) for length in lens)
    table = torch.full((len(lens), columns), -1, dtype=torch.int32)
    physical = 1  # Page 0 is the null page.
    for request, length in enumerate(lens):
        for column in range(math.ceil(length / _PAGE_SIZE)):
            if column % degree == rank:
                table[request, column] = physical
                physical += 1
    table = table.cuda()
    cache, keys = _pack_index_k_cache(
        torch.randn(
            physical * _PAGE_SIZE, _HEAD_DIM, device="cuda", generator=generator
        )
    )
    rows = len(lens) * q_len
    requests = torch.arange(len(lens), device="cuda", dtype=torch.int32)
    requests = requests.repeat_interleave(q_len)
    lengths = torch.tensor(lens, device="cuda", dtype=torch.int32)
    causal = lengths.repeat_interleave(q_len) - (q_len - 1)
    causal += torch.arange(q_len, device="cuda", dtype=torch.int32).repeat(len(lens))
    q_float = torch.randn(rows, heads, _HEAD_DIM, device="cuda", generator=generator)
    weights = torch.randn(rows, heads, device="cuda", generator=generator)
    if q_dtype == torch.float8_e4m3fn:
        q_scales = q_float.abs().amax(-1).clamp_min(1.0e-6) / 448.0
        q = (q_float / q_scales[..., None]).to(torch.float8_e4m3fn)
        q_values = q.float() * q_scales[..., None]
    else:
        q_scales = None
        q = q_float.to(torch.bfloat16)
        q_values = q.float()
    return table, cache, keys, requests, causal, q, q_scales, q_values, weights


def _reference_logits(table, keys, requests, causal, q_values, weights, scale):
    width = table.shape[1] * _PAGE_SIZE
    positions = torch.arange(width, device="cuda")
    pages = table[requests.long()][:, positions // _PAGE_SIZE]
    slots = pages.clamp_min(0).long() * _PAGE_SIZE + positions % _PAGE_SIZE
    scores = torch.einsum("thd,tsd->ths", q_values, keys[slots]).relu()
    logits = (scores * weights[..., None]).sum(1) * scale
    absent = (pages <= 0) | (positions >= causal[:, None].long())
    return logits.masked_fill(absent, -float("inf"))


def _check_selection(offsets, scores, reference, topk, initial, local, causal):
    positions = torch.arange(reference.shape[1], device="cuda")
    owned = torch.isfinite(reference)
    forced = owned & (
        (positions < initial) | (positions >= causal[:, None].long() - local)
    )
    for row in range(reference.shape[0]):
        valid = offsets[row] >= 0
        count = min(topk, int(owned[row].sum()))
        assert int(valid.sum()) == count, row
        selected = offsets[row][valid].long()
        assert selected.unique().numel() == count, row
        assert torch.isneginf(scores[row][~valid]).all(), row
        row_forced = forced[row][selected]
        assert torch.isposinf(scores[row][valid][row_forced]).all(), row
        # Forced windows always survive; the rest are the best scored.
        assert int(row_forced.sum()) == min(count, int(forced[row].sum())), row
        expected = reference[row][selected][~row_forced]
        torch.testing.assert_close(
            scores[row][valid][~row_forced], expected, rtol=1e-3, atol=2e-2
        )
        free = count - int(row_forced.sum())
        if free:
            pool = reference[row].masked_fill(forced[row], -float("inf"))
            kth = pool.topk(free).values[-1]
            assert bool((expected >= kth - 2e-2).all()), row


@pytest.mark.parametrize("q_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("degree,rank", [(1, 0), (8, 5)])
def test_owned_page_candidates_match_reference(q_dtype, heads, degree, rank):
    lens = [70_005, 9_000, 3_001, 700, 2_565]
    table, cache, keys, requests, causal, q, q_scales, q_values, weights = _owned_case(
        lens,
        q_len=6,
        heads=heads,
        degree=degree,
        rank=rank,
        q_dtype=q_dtype,
        seed=1201 + heads + degree + rank,
    )
    pages = plan_dsa_index_candidates(
        q,
        weights,
        cache,
        table,
        requests,
        causal,
        page_size=_PAGE_SIZE,
        logits_dtype=torch.float32,
        query_group_size=6,
    )
    assert pages is not None and pages.kernel == _LEAF
    offsets, scores = dsa_index_candidates(
        q,
        weights,
        cache,
        table,
        requests,
        causal,
        page_size=_PAGE_SIZE,
        topk=2048,
        softmax_scale=0.1,
        initial_tokens=0,
        local_tokens=0,
        solution=None,
        pages=pages,
        q_scales=q_scales,
        query_group_size=6,
        logits_dtype=torch.float32,
    )
    reference = _reference_logits(table, keys, requests, causal, q_values, weights, 0.1)
    # Offsets are request-relative global positions.
    _check_selection(offsets, scores, reference, 2048, 0, 0, causal)


# Long requests around ones with no owned keys or one tile give programs
# shares of the key tiles that finish one request and start the next.
_LONG_RAGGED_LENS = [450_000, 70, 1_000, 400_000, 64 * 8 + 9, 70, 300_000, 5_000]


@pytest.mark.parametrize(
    "q_len,lens",
    [(q_len, [40_000, 6_100, 3_001, 64 * 7 + 3, 70]) for q_len in (1, 6)]
    + [(6, _LONG_RAGGED_LENS)],
)
def test_grouped_rows_scorer_matches_the_row_scorer(q_len, lens):
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.owned_rows_logits import (
        launch_gluon_dsa_owned_rows_logits_gfx1250,
        owned_rows_logits_supported,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        launch_gluon_dsa_owned_page_logits_gfx1250,
    )

    table, cache, _, requests, causal, q, q_scales, _, weights = _owned_case(
        lens,
        q_len=q_len,
        heads=32,
        degree=8,
        rank=3,
        q_dtype=torch.float8_e4m3fn,
        seed=1203 + q_len,
    )
    # A NaN key's head scores count as zero, so every row that sees it scores
    # it zero; the row scorer stores -inf there.
    cache[_PAGE_SIZE * 2, :8] = 0x7F
    pages = plan_dsa_index_candidates(
        q,
        weights,
        cache,
        table,
        requests,
        causal,
        page_size=_PAGE_SIZE,
        logits_dtype=torch.float32,
        query_group_size=q_len,
    )
    assert owned_rows_logits_supported(
        q,
        q_scales,
        weights,
        cache,
        pages.pages,
        page_size=_PAGE_SIZE,
        query_group_size=q_len,
    )
    lengths = pages.lengths.reshape(-1).contiguous()
    grouped = launch_gluon_dsa_owned_rows_logits_gfx1250(
        q,
        q_scales,
        weights,
        cache,
        pages.pages,
        lengths,
        page_size=_PAGE_SIZE,
        softmax_scale=0.1,
        query_group_size=q_len,
    )
    expected = launch_gluon_dsa_owned_page_logits_gfx1250(
        q,
        q_scales,
        weights.contiguous(),
        cache,
        pages.pages,
        lengths,
        page_size=_PAGE_SIZE,
        softmax_scale=0.1,
    )
    saw_nan = False
    for row, length in enumerate(lengths.tolist()):
        got, want = grouped[row, :length], expected[row, :length]
        nonfinite = ~torch.isfinite(want)
        saw_nan |= bool(nonfinite.any())
        assert (got[nonfinite] == 0).all(), row
        torch.testing.assert_close(
            got[~nonfinite], want[~nonfinite], rtol=1e-4, atol=1e-4
        )
    assert saw_nan


@pytest.mark.parametrize("lens", [[515], _LONG_RAGGED_LENS])
def test_grouped_decode_rows_match_the_row_scorer(lens):
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.owned_rows_logits import (
        launch_gluon_dsa_decode_rows_logits_gfx1250,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        launch_gluon_dsa_owned_page_logits_gfx1250,
    )

    q_len = 4
    # One rank owning every page is a KVP1 block table.
    table, cache, _, _, causal, q, q_scales, _, weights = _owned_case(
        lens,
        q_len=q_len,
        heads=32,
        degree=1,
        rank=0,
        q_dtype=torch.float8_e4m3fn,
        seed=1204 + len(lens),
    )
    seq_lens = torch.tensor(lens, device="cuda", dtype=torch.int32)
    grouped = launch_gluon_dsa_decode_rows_logits_gfx1250(
        q,
        q_scales,
        weights,
        cache,
        table,
        seq_lens,
        page_size=_PAGE_SIZE,
        softmax_scale=0.1,
        q_len_per_req=q_len,
    )
    expected = launch_gluon_dsa_owned_page_logits_gfx1250(
        q,
        q_scales,
        weights.contiguous(),
        cache,
        table.repeat_interleave(q_len, dim=0),
        causal,
        page_size=_PAGE_SIZE,
        softmax_scale=0.1,
    )
    for row, length in enumerate(causal.clamp_min(0).tolist()):
        torch.testing.assert_close(
            grouped[row, :length], expected[row, :length], rtol=1e-4, atol=1e-4
        )


def test_owned_page_candidates_windows_scores_out_and_graph_replay():
    lens = [5_000, 1_300, 64 * 9 + 7]
    table, cache, keys, requests, causal, q, q_scales, q_values, weights = _owned_case(
        lens,
        q_len=2,
        heads=32,
        degree=4,
        rank=1,
        q_dtype=torch.float8_e4m3fn,
        seed=1202,
    )
    topk, initial, local = 512, 4, 8
    scores_out = torch.full((q.shape[0], topk + 2), 7.0, device="cuda")

    def run():
        pages = plan_dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            causal,
            page_size=_PAGE_SIZE,
            logits_dtype=torch.float32,
            query_group_size=1,
        )
        return dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            causal,
            page_size=_PAGE_SIZE,
            topk=topk,
            softmax_scale=0.25,
            initial_tokens=initial,
            local_tokens=local,
            solution=None,
            pages=pages,
            q_scales=q_scales,
            scores_out=scores_out[:, 1:-1],
            logits_dtype=torch.float32,
        )

    offsets, scores = run()
    assert scores.data_ptr() == scores_out[:, 1:-1].data_ptr()
    assert (scores_out[:, [0, -1]] == 7.0).all()
    reference = _reference_logits(
        table, keys, requests, causal, q_values, weights, 0.25
    )
    _check_selection(offsets, scores, reference, topk, initial, local, causal)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_offsets, graph_scores = run()
    causal.sub_(64 * 3 + 5)
    graph.replay()
    reference = _reference_logits(
        table, keys, requests, causal, q_values, weights, 0.25
    )
    _check_selection(
        graph_offsets, graph_scores, reference, topk, initial, local, causal
    )


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("topk", [2048])
def test_unfilled_pages_select_alike_after_longer_rows(topk, fused):
    # A replay whose rows are shorter than the last one's leaves that replay's
    # pages and positions past each row's length; nothing reads them.
    table, cache, _, requests, causal, q, q_scales, _, weights = _owned_case(
        [70_005, 9_000, 3_001],
        q_len=6,
        heads=32,
        degree=8,
        rank=3,
        q_dtype=torch.float8_e4m3fn,
        seed=1205,
    )
    scores_out = torch.empty((q.shape[0], topk), device="cuda") if fused else None

    def run(fill):
        pages = plan_dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            causal,
            page_size=_PAGE_SIZE,
            logits_dtype=torch.float32,
            query_group_size=6,
            fill=fill,
        )
        return dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            causal,
            page_size=_PAGE_SIZE,
            topk=topk,
            softmax_scale=0.1,
            initial_tokens=0,
            local_tokens=0,
            solution=None,
            pages=pages,
            q_scales=q_scales,
            query_group_size=6,
            scores_out=scores_out,
            logits_dtype=torch.float32,
        )

    run(False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        offsets, scores = run(False)
    graph.replay()
    causal.sub_(64 * 40 + 7)
    graph.replay()
    offsets, scores = offsets.clone(), scores.clone()
    expected_offsets, expected_scores = run(True)
    assert torch.equal(offsets, expected_offsets)
    assert torch.equal(scores.view(torch.int32), expected_scores.view(torch.int32))


# The owned-row top-k's first radix pass buckets the key's top byte, where
# scores collide most: a few distinct values, scores that share all but the
# low mantissa bits, and both signs. Ties at the k-th score keep the lowest
# offsets. Past two rows per compute unit it takes 16-warp programs over
# 4096-key tiles.
@pytest.mark.parametrize("rows_per_cu", [0, 3])
@pytest.mark.parametrize("band", ["tied", "signed"])
@pytest.mark.parametrize("topk", [2048])
def test_row_bounded_topk_resolves_ties_to_the_lowest_offsets(band, topk, rows_per_cu):
    compute_units = torch.cuda.get_device_properties(0).multi_processor_count
    rows, width = max(12, rows_per_cu * compute_units), 1 << 16
    generator = torch.Generator(device="cuda").manual_seed(topk + len(band))
    shape = (rows, width)
    if band == "tied":
        logits = torch.randint(0, 6, shape, device="cuda", generator=generator) / 4
    elif band == "clustered":
        noise = torch.rand(shape, device="cuda", generator=generator)
        logits = 1.0 + noise * 2.0**-12
    else:
        logits = torch.randn(shape, device="cuda", generator=generator)
    lengths = torch.randint(
        topk + 1, width + 1, (rows,), device="cuda", generator=generator
    ).int()
    lengths[:3] = torch.tensor([0, topk, 27_168])

    offsets, counts = gluon_dsa_row_bounded_logical_topk_gfx1250(
        logits.float().contiguous(), None, lengths, topk=topk
    )

    owned = torch.arange(width, device="cuda") < lengths[:, None]
    keys = torch.where(owned, -logits, float("inf"))
    expected = torch.sort(keys, dim=1, stable=True).indices[:, :topk].int()
    expected_counts = lengths.clamp(max=topk)
    expected[torch.arange(topk, device="cuda") >= expected_counts[:, None]] = -1
    assert torch.equal(counts, expected_counts)
    assert torch.equal(offsets.sort(dim=1).values, expected.sort(dim=1).values)


# The owned-row top-k writes its candidates' positions and scores as the
# gather after it would: empty, short and exactly-topk rows, -inf scores (a
# masked window, a row of them), and a scores buffer wider than the selection.
@pytest.mark.parametrize("rows_per_cu,pages", [(0, 600), (3, 600), (0, 2100)])
@pytest.mark.parametrize("topk", [2048])
def test_row_bounded_candidates_match_the_gathered_selection(topk, rows_per_cu, pages):
    compute_units = torch.cuda.get_device_properties(0).multi_processor_count
    rows = max(24, rows_per_cu * compute_units)
    width = pages * _PAGE_SIZE
    generator = torch.Generator(device="cuda").manual_seed(topk + rows)
    logits = torch.randn((rows, width), device="cuda", generator=generator)
    lengths = torch.randint(
        topk + 1, width + 1, (rows,), device="cuda", generator=generator
    ).int()
    lengths[:4] = torch.tensor([0, 1, topk, topk - 3])
    logits[4, : width // 2] = float("-inf")
    logits[5] = float("-inf")
    positions = torch.randint(
        0, 1 << 20, (rows, pages), device="cuda", generator=generator
    ).int()
    offsets, _ = gluon_dsa_row_bounded_logical_topk_gfx1250(
        logits, None, lengths, topk=topk
    )
    expected_positions, expected_scores = gather_index_candidates(
        offsets,
        logits,
        positions,
        _PAGE_SIZE,
        lengths=lengths,
        scores_out=torch.full((rows, topk + 2), 7.0, device="cuda"),
    )
    scores_out = torch.full((rows, topk + 2), 7.0, device="cuda")

    candidates, scores = gluon_dsa_row_bounded_candidates_gfx1250(
        logits,
        lengths,
        positions,
        page_size=_PAGE_SIZE,
        topk=topk,
        scores_out=scores_out,
    )

    assert scores is scores_out
    assert torch.equal(candidates, expected_positions)
    assert torch.equal(scores, expected_scores)


@pytest.mark.parametrize("pages", [2048, 2052, 4096, 4097])
@pytest.mark.parametrize("tied", [True, False])
def test_row_bounded_candidates_at_tile_boundaries(pages, tied):
    # A partial last page leaves its unused scores and all later pages unset.
    topk = 2048
    ends = [
        0,
        1,
        2047,
        2048,
        2049,
        4095,
        4096,
        4097,
        6331,
        7168,
        8191,
        8192,
        8193,
        8360,
        12287,
        12288,
        12289,
        16383,
        16384,
        16385,
        20480,
        24577,
    ]
    lengths = torch.tensor(ends, device="cuda", dtype=torch.int32)
    rows = len(ends)
    generator = torch.Generator(device="cuda").manual_seed(2026)
    logits = torch.randn((rows, pages * _PAGE_SIZE), device="cuda", generator=generator)
    if tied:
        logits.round_()
        logits[10].fill_(1.0)
        logits[11].fill_(-float("inf"))
        logits[12, :8200:3] = -float("inf")
    columns = torch.arange(logits.shape[1], device="cuda")
    logits.masked_fill_(columns[None, :] >= lengths[:, None], float("nan"))
    positions = torch.randint(
        0, 1 << 20, (rows, pages), device="cuda", generator=generator
    ).int()
    starts = torch.arange(pages, device="cuda") * _PAGE_SIZE
    positions.masked_fill_(starts[None, :] >= lengths[:, None], -1)
    offsets, _ = gluon_dsa_row_bounded_logical_topk_gfx1250(
        logits, None, lengths, topk=topk
    )
    expected_positions, expected_scores = gather_index_candidates(
        offsets,
        logits,
        positions,
        _PAGE_SIZE,
        lengths=lengths,
        scores_out=torch.full((rows, topk + 2), 7.0, device="cuda"),
    )
    dst = torch.full_like(expected_scores, 7.0)
    selected, scores = gluon_dsa_row_bounded_candidates_gfx1250(
        logits, lengths, positions, page_size=_PAGE_SIZE, topk=topk, scores_out=dst
    )
    assert scores is dst
    assert torch.equal(selected, expected_positions)
    assert torch.equal(scores.view(torch.int32), expected_scores.view(torch.int32))
    assert torch.all(dst[:, topk:] == 7.0)


# Past the 16384 page positions staged in LDS, a row's pages map through
# global memory (a KVP8 decode table spans --max-model-len: 16386 pages at
# 1048560 tokens): selections that reach into the tail pages or lie only
# there, a row ending inside its last page, and ties at the k-th score.
@pytest.mark.parametrize("pages", [16384, 16386])
def test_row_bounded_candidates_map_pages_past_the_staged_positions(pages):
    rows, topk, staged = 8, 2048, 16384 * _PAGE_SIZE
    width = pages * _PAGE_SIZE
    generator = torch.Generator(device="cuda").manual_seed(pages)
    logits = torch.randn((rows, width), device="cuda", generator=generator)
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    lengths[1] = width - 37
    logits[2, staged - 1500 :] += 8.0
    logits[3, : width - 3000] = float("-inf")
    logits[4] = torch.randint(0, 6, (width,), device="cuda", generator=generator) / 4
    logits[4, staged - 64 :] = 2.0
    logits[5, : staged - 64] = float("-inf")
    logits[5, staged - 64 :] = 1.0
    lengths[6] = 27_168
    positions = torch.randint(
        0, 1 << 20, (rows, pages), device="cuda", generator=generator
    ).int()
    offsets, _ = gluon_dsa_row_bounded_logical_topk_gfx1250(
        logits, None, lengths, topk=topk
    )
    expected_positions, expected_scores = gather_index_candidates(
        offsets,
        logits,
        positions,
        _PAGE_SIZE,
        lengths=lengths,
        scores_out=torch.full((rows, topk), 7.0, device="cuda"),
    )
    if pages > 16384:
        assert (offsets[2:6] >= staged).any(dim=1).all()
    assert gluon_dsa_row_bounded_candidates_supported(positions)

    candidates, scores = gluon_dsa_row_bounded_candidates_gfx1250(
        logits,
        lengths,
        positions,
        page_size=_PAGE_SIZE,
        topk=topk,
        scores_out=torch.full((rows, topk), 7.0, device="cuda"),
    )

    assert torch.equal(candidates, expected_positions)
    assert torch.equal(scores, expected_scores)
