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

"""Check the KVP decode candidates select on long rows against an exact top-k.

From 2 * top-k 8-key vectors (32K local keys) the select bounds a row's k-th key
by the vectors' maxima. Index keys that repeat within a page score alike, so
that bound lists several times the top-k as candidates: rows whose candidates
fit the shared lists, and rows that overflow them into the select over every key.
A last case reads rows that start past 2**31 bytes into the logits scratch. The
reference takes each row's top-k order keys (ties to the lowest keys) from the
same logits and lists them in key order, so positions and scores match bit for
bit.
"""

from __future__ import annotations

import pytest
import torch
from utils import is_nvidia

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

from tokenspeed_kernel.ops.attention.dsa import cute_dsl as dsa_cute_dsl  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa import plan_dsa_index_candidates  # noqa: E402

if dsa_cute_dsl._fused_indexer is None:
    pytest.skip("the fused CuTe DSL decode top-k is not built", allow_module_level=True)

indexer = dsa_cute_dsl._fused_indexer
PAGE, HEADS, DIM, TOPK, GROUP = 64, 32, 128, 2048, 8
SOFTMAX_SCALE = DIM**-0.5 * HEADS**-0.5


def _order_keys(logits: torch.Tensor) -> torch.Tensor:
    """The select's order keys (int64): a larger logit, a larger key; -0 as +0."""
    bits = logits.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    bits = torch.where(bits == 0x80000000, torch.zeros_like(bits), bits)
    negative = (bits & 0x80000000) != 0
    return torch.where(negative, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


def _bound_counts(keys: torch.Tensor) -> tuple[int, int]:
    """(hot vectors, candidates) of a row of at least 2 * top-k vectors: the 8-key
    vectors and the keys that reach the select's bound, the top 22 bits of the
    k-th largest vector maximum."""
    maxima = keys.view(-1, 8).max(1).values
    low = (torch.topk(maxima, TOPK).values[-1] >> 10) << 10
    return int((maxima >= low).sum()), int((keys >= low).sum())


def _exact(
    logits: torch.Tensor,
    start: int,
    length: int,
    columns: torch.Tensor,
    topk: int = TOPK,
):
    """Row ``[start, start + length)`` of the scratch: its top-k keys (ties to the
    lowest) in key order -> (logical positions, FP32 logits)."""
    row = logits[start : start + length]
    keys = _order_keys(row)
    index = torch.arange(length, device=row.device, dtype=torch.int64)
    # Larger keys first, lower keys first among equals (keys are 32-bit).
    order = torch.argsort(
        (keys << length.bit_length()) + (length - 1 - index), descending=True
    )
    chosen = torch.sort(order[:topk]).values
    logical = columns[chosen // PAGE].to(torch.int64) * PAGE + chosen % PAGE
    return logical.to(torch.int32), row[chosen]


def _correlated_inputs(length: int, kind: str, seed: int, degree=8, rank=3):
    """One request whose last row sees ``length`` keys over a cyclic ``degree``-way
    placement, on ``rank``: its plane, block table and rows. ``kind`` "page"
    repeats each page's first key with 1 byte in 16 redrawn; "vector" repeats
    each 8-key vector's first key exactly."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    columns = -(-length // PAGE)
    pages = columns + 1
    plane = torch.randint(
        0, 0x7E, (pages * PAGE, DIM + 4), dtype=torch.uint8, device="cuda", generator=g
    )
    plane |= (torch.randint(0, 2, plane.shape, device="cuda", generator=g) * 0x80).to(
        torch.uint8
    )
    keys = plane.view(pages, -1)[:, : PAGE * DIM].view(pages, PAGE, DIM)
    if kind == "page":
        redraw = torch.rand(keys.shape, device="cuda", generator=g) < 1 / 16
        keys.copy_(torch.where(redraw, keys, keys[:, :1, :].expand_as(keys)))
    else:
        vectors = keys.view(pages, PAGE // 8, 8, DIM)
        vectors.copy_(vectors[:, :, :1, :].expand_as(vectors))
    # UE8M0 scale bytes of 2**0 for every key.
    plane.view(pages, -1)[:, PAGE * DIM :] = 127
    table = torch.full((1, columns), -1, dtype=torch.int32, device="cuda")
    free = 1
    for column in range(columns):
        if column % degree == rank:
            table[0, column] = free
            free += 1
    requests = torch.zeros(GROUP, dtype=torch.int32, device="cuda")
    causal = (
        length - (GROUP - 1) + torch.arange(GROUP, device="cuda", dtype=torch.int32)
    )
    q = torch.randn((GROUP, HEADS, DIM), device="cuda", generator=g).bfloat16()
    weights = torch.randn((GROUP, HEADS), device="cuda", generator=g).bfloat16()
    return plane, table, requests, causal.int(), q, weights


def _select(select, logits, tops, row_ends, global_ends, columns, rows, topk=TOPK):
    positions = torch.full((rows, topk), 7, dtype=torch.int32, device="cuda")
    scores = torch.full((rows, topk), 7.0, dtype=torch.float32, device="cuda")
    select(logits, tops, row_ends[GROUP - 1 :: GROUP], row_ends, global_ends,
           columns, positions, scores)  # fmt: skip
    torch.cuda.synchronize()
    return positions, scores


@pytest.mark.parametrize(
    "kind,listed",
    [("page", True), ("vector", False)],
    ids=["candidates-fit-the-lists", "candidates-overflow-the-lists"],
)
def test_long_correlated_rows_select_the_exact_top_k(kind, listed):
    # 37.5K local keys per row: past 2 * top-k vectors, so the maxima bound.
    plane, table, requests, causal, q, weights = _correlated_inputs(300_000, kind, 7)
    pages = plan_dsa_index_candidates(
        q, weights, plane, table, requests, causal, page_size=PAGE,
        solution="deep_gemm", logits_dtype=torch.float32, query_group_size=GROUP,
    )  # fmt: skip
    assert pages is not None
    row_ends = pages.lengths.view(-1)
    assert int(row_ends.min()) >= 2 * TOPK * 8
    q_fp8, folded = dsa_cute_dsl.quantize_index_query_weights(q, weights, SOFTMAX_SCALE)
    tiles = -(-int(row_ends[-1]) // 128)
    logits = torch.empty(GROUP * tiles * 128, dtype=torch.float32, device="cuda")
    tops = torch.empty(GROUP * tiles * 16, dtype=torch.int32, device="cuda")
    score, select = indexer.compile_candidates(
        GROUP, TOPK, platform.current_platform().sm_count, False
    )
    score(q_fp8.view(torch.uint8).view(GROUP * HEADS, DIM), folded.view(-1), plane,
          pages.pages[GROUP - 1 :: GROUP], row_ends[GROUP - 1 :: GROUP], row_ends,
          causal, logits, tops)  # fmt: skip
    columns = pages.positions[GROUP - 1 :: GROUP]
    positions, scores = _select(select, logits, tops, row_ends, causal, columns, GROUP)
    for j in range(GROUP):
        start, length = j * tiles * 128, int(row_ends[j])
        hot, candidates = _bound_counts(_order_keys(logits[start : start + length]))
        # The case's regime: about 4x (or 8x) the top-k listed, within (or past)
        # the shared lists, which hold HOT vectors and CANDIDATES keys.
        assert candidates > 3 * TOPK, (j, candidates)
        fits = hot <= indexer.HOT and candidates <= indexer.CANDIDATES
        assert fits == listed, (j, hot, candidates)
        want_positions, want_scores = _exact(logits, start, length, columns[0])
        assert torch.equal(positions[j], want_positions), j
        assert torch.equal(
            scores[j].view(torch.int32), want_scores.view(torch.int32)
        ), j


def test_rows_past_two_gib_of_logits_select_the_exact_top_k():
    # Request 0's last row sees 2**26 local keys, so its 8 scratch rows span
    # 2**29 logits and request 1's rows start at 2**31 bytes. Its other rows see
    # few keys and read only their head; only request 1 is checked.
    far, near, length = 1 << 26, 1000, 40_000
    rows = 2 * GROUP
    columns = torch.arange(far // PAGE, device="cuda", dtype=torch.int32)
    columns = columns.expand(2, -1).contiguous()
    row_ends = torch.full((rows,), near, dtype=torch.int32, device="cuda")
    row_ends[GROUP - 1] = far
    row_ends[GROUP:] = (
        length - (GROUP - 1) + torch.arange(GROUP, device="cuda", dtype=torch.int32)
    )
    global_ends = row_ends * 8
    span = (far // 128, -(-length // 128))  # each request's 128-key tiles per row
    start = GROUP * span[0] * 128
    logits = torch.empty(
        start + GROUP * span[1] * 128, dtype=torch.float32, device="cuda"
    )
    g = torch.Generator(device="cuda").manual_seed(11)
    for j in range(GROUP - 1):
        logits[j * span[0] * 128 : j * span[0] * 128 + near].normal_(generator=g)
    last = (GROUP - 1) * span[0] * 128
    logits[last : last + far].normal_(generator=g)
    logits[start:].normal_(generator=g)
    tops = torch.zeros(logits.numel() // 8, dtype=torch.int32, device="cuda")
    rows_read = [(last, far, far)] + [
        (start + j * span[1] * 128, span[1] * 128, int(row_ends[GROUP + j]))
        for j in range(GROUP)
    ]
    for row_start, slots, end in rows_read:
        # As the scorer writes them: keys past the row's end count as order key 0.
        keys = _order_keys(logits[row_start : row_start + slots])
        keys[end:] = 0
        maxima = keys.view(-1, 8).max(1).values
        tops[row_start // 8 : (row_start + slots) // 8] = maxima.to(torch.int32)
    assert start * 4 >= 1 << 31
    _, select = indexer.compile_candidates(
        GROUP, TOPK, platform.current_platform().sm_count, False
    )
    positions, scores = _select(
        select, logits, tops, row_ends, global_ends, columns, rows
    )
    for j in range(GROUP):
        row_start = start + j * span[1] * 128
        want_positions, want_scores = _exact(
            logits, row_start, int(row_ends[GROUP + j]), columns[1]
        )
        assert torch.equal(positions[GROUP + j], want_positions), j
        assert torch.equal(
            scores[GROUP + j].view(torch.int32), want_scores.view(torch.int32)
        ), j


@pytest.mark.parametrize("topk", [1024, 2048, 3072, 4096])
@pytest.mark.parametrize("tied", [False, True], ids=["distinct", "tied"])
def test_rows_of_every_bound_select_the_exact_top_k(topk, tied):
    # Rows from just past top-k keys to past 2 * top-k vectors: bounds from the
    # keys (some held in registers, at top-k up to 2048) and from the vector
    # maxima, short and long candidate lists, and (tied) many ties at the k-th key.
    vectors = 2 * topk
    lengths = [topk + 1, 3 * topk, 4 * topk + 5, 8 * vectors - 9, 8 * vectors - 1]
    lengths += [8 * vectors + 3, 12 * vectors + 1, 16 * vectors]
    row_ends = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    span = -(-lengths[-1] // 128) * 128
    g = torch.Generator(device="cuda").manual_seed(topk + tied)
    logits = torch.randn(GROUP * span, device="cuda", generator=g)
    if tied:
        # Adding +0 turns -0 into +0, which the select emits for both.
        logits = torch.round(logits * 4) / 4 + 0.0
    tops = torch.zeros(logits.numel() // 8, dtype=torch.int32, device="cuda")
    for j, end in enumerate(lengths):
        # As the scorer writes them: keys past the row's end count as order key 0.
        keys = _order_keys(logits[j * span : (j + 1) * span])
        keys[end:] = 0
        tops[j * span // 8 : (j + 1) * span // 8] = (
            keys.view(-1, 8).max(1).values.to(torch.int32)
        )
    columns = torch.arange(span // PAGE, device="cuda", dtype=torch.int32)[None]
    _, select = indexer.compile_candidates(
        GROUP, topk, platform.current_platform().sm_count, False
    )
    positions, scores = _select(
        select, logits, tops, row_ends, row_ends * 8, columns, GROUP, topk
    )
    for j, end in enumerate(lengths):
        want_positions, want_scores = _exact(logits, j * span, end, columns[0], topk)
        assert torch.equal(positions[j], want_positions), j
        assert torch.equal(
            scores[j].view(torch.int32), want_scores.view(torch.int32)
        ), j
