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

"""Check the owned selection from every rank's best scores against the owned
selection from all of them.

Every rank sends its best quarter or half of its candidate scores
(``dsa_send_owned_topm``); ``dsa_select_owned_topm`` must give each rank the
slots and counts ``dsa_select_owned_candidates`` gives from every rank's full
scores, bit for bit: with skewed rows whose best scores cannot vouch for one
rank or for half of them at once, ties at the cut across ranks, short and
empty rows, NaN, signed zeros and infinities. Each rank's full scores sit in
its own buffer, read through the address the selection pulls from. Then
positions past int32 offsets, one compile across batch rows, a captured graph
replayed over new scores, and the sizes it refuses.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_cute_compile, is_nvidia

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
from tokenspeed_kernel import platform  # noqa: E402

if (
    not platform.ArchVersion(10, 0)
    <= platform.current_platform().arch_version
    <= platform.ArchVersion(10, 7)
):
    pytest.skip("requires SM100, SM103 or SM107", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    dsa_select_owned_candidates,
    dsa_select_owned_topm,
    dsa_select_owned_topm_supported,
    dsa_send_owned_topm,
)

_PAGE, _TOPK = 64, 2048
_SENT = _TOPK // 4


def _scores(
    case: str, degree: int, rows: int, seed: int, sent: int = _SENT
) -> torch.Tensor:
    """Every rank's FP32 ``[degree, rows, topk]`` candidate scores; ``sent`` is how
    many best scores each rank sends."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn((degree, rows, _TOPK), device="cuda", generator=g)
    live = torch.full_like(base, -torch.inf)
    if case == "spread":
        # About 750 live candidates a rank, as a 6000-token context has.
        live[:, :, :750] = base[:, :, :750]
        return live
    if case == "skewed":
        # One rank holds most of each row's merged keys.
        base[0] += 1.5
        return base
    if case == "one rank holds all":
        base[0] += 100.0
        return base
    if case == "half the ranks hold all":
        odd_ranks = base[1:]
        odd_ranks[::2] += 100.0
        return base
    if case == "ties":
        return torch.randint(0, 6, base.shape, device="cuda", generator=g).float()
    if case == "all equal":
        return torch.full_like(base, 1.5)
    if case == "short":
        live[:, :, :200] = base[:, :, :200]
        live[:, -1] = -torch.inf
        return live
    if case == "sent live each":
        live[:, :, :sent] = base[:, :, :sent]
        return live
    if case == "one full rank":
        live[:, :, :300] = base[:, :, :300]
        live[degree // 2] = base[degree // 2] + 5.0
        return live
    if case == "nan, zeros and inf":
        base[:, :, ::5] = float("nan")
        base[:, :, 1::9] = -0.0
        base[:, :, 2::9] = 0.0
        base[-1, :, 3::11] = float("inf")
        return base
    raise AssertionError(case)


def _tables(rows: int, seed: int):
    """Positions, local pages (some not owned) and the row's request."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    requests = max(1, rows // 4)
    pages = 128
    table = (
        torch.randperm(2 * requests * pages, device="cuda", generator=g)[
            : requests * pages
        ]
        .view(requests, pages)
        .int()
    )
    table[:, ::7] = -1
    positions = torch.randint(
        -1, pages * _PAGE, (rows, _TOPK), device="cuda", generator=g, dtype=torch.int32
    )
    row_requests = (torch.arange(rows, device="cuda") // 4).clamp(max=requests - 1)
    return positions, table, row_requests.int()


def _gather_best(
    scores: torch.Tensor, sent: int = _SENT
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every rank's best scores, rank-major, and every rank's score address."""
    degree, rows, _ = scores.shape
    best = torch.empty((degree, rows, sent), device="cuda", dtype=torch.float32)
    for rank_scores, rank_best in zip(scores, best, strict=True):
        dsa_send_owned_topm(rank_scores, ranks=degree, out=rank_best, solution=None)
    peers = torch.tensor(
        [scores[rank].data_ptr() for rank in range(degree)],
        device="cuda",
        dtype=torch.int64,
    )
    return best, peers


def _assert_each_rank_matches(scores, best, peers, positions, table, requests):
    degree, rows, _ = scores.shape
    for rank in range(degree):
        want = dsa_select_owned_candidates(
            scores,
            positions,
            table,
            requests,
            rank=rank,
            topk=_TOPK,
            page_size=_PAGE,
            solution="cute_dsl",
        )
        out = torch.full((rows, _TOPK), 7, device="cuda", dtype=torch.int32)
        lens_out = torch.full((rows,), 7, device="cuda", dtype=torch.int32)
        got = dsa_select_owned_topm(
            best,
            peers,
            positions,
            table,
            requests,
            rank=rank,
            topk=_TOPK,
            page_size=_PAGE,
            solution=None,
            out=out,
            lens_out=lens_out,
        )
        torch.testing.assert_close(got[0], want[0], atol=0, rtol=0)
        torch.testing.assert_close(got[1], want[1], atol=0, rtol=0)


@pytest.mark.parametrize("sent", [_SENT, _TOPK // 2])
@pytest.mark.parametrize("degree", [2, 4, 8])
@pytest.mark.parametrize(
    "case",
    [
        "spread",
        "skewed",
        "one rank holds all",
        "half the ranks hold all",
        "ties",
        "all equal",
        "short",
        "sent live each",
        "one full rank",
        "nan, zeros and inf",
    ],
)
def test_best_scores_select_each_ranks_share_bit_for_bit(degree, case, sent):
    rows = 48
    scores = _scores(case, degree, rows, seed=sum(map(ord, case)) + degree, sent=sent)
    positions, table, requests = _tables(rows, seed=degree)
    best, peers = _gather_best(scores, sent)
    _assert_each_rank_matches(scores, best, peers, positions, table, requests)


def test_send_keeps_each_rows_best_live_scores():
    scores = _scores("nan, zeros and inf", 1, 33, seed=5)[0]
    scores[3, _SENT - 9 :] = -torch.inf
    out = torch.empty((33, _SENT), device="cuda", dtype=torch.float32)
    dsa_send_owned_topm(scores, ranks=8, out=out, solution=None)
    live = torch.where(scores.isnan(), torch.full_like(scores, -torch.inf), scores)
    want = live.sort(dim=-1, descending=True).values[:, :_SENT]
    torch.testing.assert_close(
        out.sort(dim=-1, descending=True).values, want, atol=0, rtol=0
    )
    # Row 3 has fewer live scores than fit: all of them, then -inf.
    assert int((out[3] != -torch.inf).sum()) == int((live[3] != -torch.inf).sum())


def test_best_scores_read_positions_past_int32_offsets():
    # This rank's candidate positions in rows an int32 stride apart, the last
    # row past 2**31 elements, selected into the caller's rows of wider buffers.
    degree, rows = 2, 4
    scores = _scores("skewed", degree, rows, seed=23)
    positions, table, requests = _tables(rows, seed=23)
    best, peers = _gather_best(scores)
    want = dsa_select_owned_candidates(
        scores,
        positions,
        table,
        requests,
        rank=0,
        topk=_TOPK,
        page_size=_PAGE,
        solution="cute_dsl",
    )
    assert int(want[1][-1]) > 0
    stride = (2**31 // (rows - 1) + 64) // 64 * 64
    storage = torch.empty((rows - 1) * stride + _TOPK, device="cuda", dtype=torch.int32)
    far = storage.as_strided((rows, _TOPK), (stride, 1))
    far.copy_(positions)
    assert (rows - 1) * far.stride(0) > 2**31
    out = torch.full((rows + 2, _TOPK), 7, device="cuda", dtype=torch.int32)
    lens_out = torch.full((rows + 2,), 7, device="cuda", dtype=torch.int32)

    dsa_select_owned_topm(
        best,
        peers,
        far,
        table,
        requests,
        rank=0,
        topk=_TOPK,
        page_size=_PAGE,
        solution=None,
        out=out[1 : rows + 1],
        lens_out=lens_out[1 : rows + 1],
    )

    torch.testing.assert_close(out[1 : rows + 1], want[0], atol=0, rtol=0)
    torch.testing.assert_close(lens_out[1 : rows + 1], want[1], atol=0, rtol=0)
    assert (out[0] == 7).all() and (out[rows + 1] == 7).all()


def test_best_scores_compile_once_across_batch_rows():
    def select(rows):
        scores = _scores("skewed", 8, rows, seed=rows)
        positions, table, requests = _tables(rows, seed=rows)
        best, peers = _gather_best(scores)
        dsa_select_owned_topm(
            best,
            peers,
            positions,
            table,
            requests,
            rank=1,
            topk=_TOPK,
            page_size=_PAGE,
            solution=None,
            out=torch.empty((rows, _TOPK), device="cuda", dtype=torch.int32),
            lens_out=torch.empty((rows,), device="cuda", dtype=torch.int32),
        )

    select(1)
    with assert_no_cute_compile():
        for rows in (3, 37, 64, 300):
            select(rows)


def test_captured_best_scores_selection_replays_over_new_scores():
    degree, rows, rank = 8, 64, 5
    scores = _scores("spread", degree, rows, seed=1)
    positions, table, requests = _tables(rows, seed=1)
    best = torch.empty((degree, rows, _SENT), device="cuda", dtype=torch.float32)
    peers = torch.tensor(
        [scores[q].data_ptr() for q in range(degree)], device="cuda", dtype=torch.int64
    )
    out = torch.empty((rows, _TOPK), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)

    def step():
        for rank_scores, rank_best in zip(scores, best, strict=True):
            dsa_send_owned_topm(rank_scores, ranks=degree, out=rank_best, solution=None)
        dsa_select_owned_topm(
            best,
            peers,
            positions,
            table,
            requests,
            rank=rank,
            topk=_TOPK,
            page_size=_PAGE,
            solution=None,
            out=out,
            lens_out=lens_out,
        )

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    # Rows whose best scores vouch for every rank, then rows that pull ranks.
    for case in ("spread", "half the ranks hold all", "ties"):
        scores.copy_(_scores(case, degree, rows, seed=7))
        graph.replay()
        want = dsa_select_owned_candidates(
            scores,
            positions,
            table,
            requests,
            rank=rank,
            topk=_TOPK,
            page_size=_PAGE,
            solution="cute_dsl",
        )
        torch.testing.assert_close(out, want[0], atol=0, rtol=0)
        torch.testing.assert_close(lens_out, want[1], atol=0, rtol=0)
    graph.reset()


def test_best_scores_refuse_sizes_they_cannot_take():
    assert dsa_select_owned_topm_supported(
        ranks=8, topk=2048, sent=512, score_dtype=torch.float32, solution=None
    )
    # BF16 indexer logits keep the full exchange, which already halves its bytes.
    assert not dsa_select_owned_topm_supported(
        ranks=8, topk=2048, sent=512, score_dtype=torch.bfloat16, solution=None
    )
    for ranks, topk, sent in (
        # Not a power of two.
        (3, 2048, 512),
        # Best scores that do not split into whole CTA rows.
        (8, 2048, 384),
        # Nothing left to vouch for.
        (8, 2048, 2048),
        # Every rank's best scores and this rank's past the registers.
        (16, 2048, 512),
        # A row narrower than a pulled row's vector loads.
        (8, 512, 256),
    ):
        assert not dsa_select_owned_topm_supported(
            ranks=ranks,
            topk=topk,
            sent=sent,
            score_dtype=torch.float32,
            solution=None,
        )
