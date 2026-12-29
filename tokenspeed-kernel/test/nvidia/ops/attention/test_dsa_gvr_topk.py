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

"""The GVR top-k (``gvr_decode_topk``, ``gvr_prefill_topk``) against ``torch.topk``.

Each row's selected values must equal the top of its candidates (equal scores
may pick any of the tied keys): a decode row's causal window, a prefill row's
``[start, end)`` range, whose offsets are relative to its start. A row of at
most K candidates takes them in order and then ``-1``. Columns outside the
candidates hold +inf, so a read outside them would be selected. A warmup call
compiles every later decode batch and every prefill plan, a serving decode batch
without a decode plan selects through the prefill plans without compiling, and
decode CUDA graph replay follows new lengths and scores.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel import compile_monitor
from utils import assert_no_cute_compile, is_nvidia

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
from tokenspeed_kernel.ops.attention.dsa import gvr_topk  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.platform import pdl_enabled  # noqa: E402

if not gvr_topk.has_gvr_topk():
    pytest.skip("GVR top-k runs on SM 10.0, 10.3 and 10.7", allow_module_level=True)

# Block-table capacity: the envelope every call of a server shares.
WIDTH = 1 << 17


@pytest.fixture(params=[False, True], ids=["pdl-off", "pdl-on"])
def pdl_mode(request):
    previous = pdl_enabled()
    pdl_enabled(request.param)
    try:
        yield
    finally:
        pdl_enabled(previous)


def test_deterministic_gvr_rejects_pdl():
    from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk import (
        gvr_topk_decode_self_sampling_host as host,
    )

    logits = torch.zeros(1, 4096, device="cuda")
    out = torch.empty(1, 512, dtype=torch.int32, device="cuda")
    ends = torch.full((1,), 4096, dtype=torch.int32, device="cuda")
    starts = torch.zeros_like(ends)
    opts = {"deterministic": True, "pdl": True}
    assert not host.varlen_ready(logits, out, max_seq_len=4096, **opts)
    assert not host.prefill_ready(logits, out, max_row_len=4096, **opts)
    with pytest.raises(ValueError, match="deterministic mode does not support PDL"):
        host.run_varlen(logits, ends, out, max_seq_len=4096, **opts)
    with pytest.raises(ValueError, match="deterministic mode does not support PDL"):
        host.run_prefill(logits, starts, ends, out, max_row_len=4096, **opts)
    with pytest.raises(ValueError, match="deterministic mode does not support PDL"):
        host.warmup_varlen(512, 4096, **opts)
    with pytest.raises(ValueError, match="deterministic mode does not support PDL"):
        host.warmup_prefill(512, 4096, **opts)


def _fill(logits: torch.Tensor, row_lengths: torch.Tensor, seed: int) -> None:
    """Random scores in each causal window, +inf past it."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits.fill_(float("inf"))
    for row, length in enumerate(row_lengths.tolist()):
        scores = torch.randn(length, generator=generator, device="cuda")
        logits[row, :length] = scores.to(logits.dtype)


def _decode_case(lengths, q_len_per_req: int, dtype: torch.dtype, seed: int):
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    row_lengths = gvr_topk.causal_row_lengths(seq_lens, q_len_per_req).clamp_min(0)
    logits = torch.empty(row_lengths.numel(), WIDTH, dtype=dtype, device="cuda")
    _fill(logits, row_lengths, seed)
    return logits, seq_lens, row_lengths


def _decode_select(logits, seq_lens, q_len_per_req: int, topk: int) -> torch.Tensor:
    out = torch.full(
        (logits.shape[0], topk), 0x5A5A5A5A, dtype=torch.int32, device="cuda"
    )
    return gvr_topk.gvr_decode_topk(
        logits,
        seq_lens,
        q_len_per_req=q_len_per_req,
        max_seq_len=WIDTH,
        out=out,
        deterministic=False,
    )


def _check(logits, row_lengths, out) -> None:
    topk = out.shape[1]
    for row, length in enumerate(row_lengths.tolist()):
        chosen = out[row]
        if length <= topk:
            want = torch.full_like(chosen, -1)
            want[:length] = torch.arange(length, device="cuda")
            assert torch.equal(chosen, want), row
            continue
        assert bool(((chosen >= 0) & (chosen < length)).all()), row
        assert chosen.unique().numel() == topk, row
        got = logits[row, chosen.long()].float().sort().values
        want = logits[row, :length].float().topk(topk).values.sort().values
        assert torch.equal(got, want), row


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("q_len_per_req", [1, 8])
@pytest.mark.parametrize("topk", [512, 2048])
def test_decode_selects_the_top_of_each_window(dtype, q_len_per_req, topk) -> None:
    lengths = [5, topk, topk + 1, 40_000, WIDTH]
    logits, seq_lens, row_lengths = _decode_case(
        lengths, q_len_per_req, dtype, seed=topk + q_len_per_req
    )
    out = _decode_select(logits, seq_lens, q_len_per_req, topk)
    _check(logits, row_lengths, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_warmup_compiles_every_smaller_batch(dtype, pdl_mode) -> None:
    q_len_per_req = 2
    logits, seq_lens, _ = _decode_case([3000] * 6, q_len_per_req, dtype, seed=7)
    with kernel_warmup(enabled=True):
        _decode_select(logits, seq_lens, q_len_per_req, 2048)
    with assert_no_cute_compile():
        for requests in range(1, 7):
            lengths = [2100 + 997 * r for r in range(requests)]
            logits, seq_lens, row_lengths = _decode_case(
                lengths, q_len_per_req, dtype, seed=requests
            )
            out = _decode_select(logits, seq_lens, q_len_per_req, 2048)
            _check(logits, row_lengths, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_serving_decode_without_a_plan_selects_through_prefill_plans(
    dtype, monkeypatch, pdl_mode
) -> None:
    q_len_per_req = 3
    logits, seq_lens, _ = _decode_case([5000] * 2, q_len_per_req, dtype, seed=21)
    # The first decode before serving compiles its batch and the prefill plans.
    _decode_select(logits, seq_lens, q_len_per_req, 2048)
    # mark_serving() closes the process-wide compile switch; reopen it afterwards.
    monkeypatch.setattr(compile_monitor, "_serving", False)
    compile_monitor.mark_serving()
    # Five requests: a row count no decode plan was compiled for.
    lengths = [1, 2049, 70_000, WIDTH, 3000]
    logits, seq_lens, row_lengths = _decode_case(lengths, q_len_per_req, dtype, seed=22)
    with assert_no_cute_compile():
        out = _decode_select(logits, seq_lens, q_len_per_req, 2048)
    _check(logits, row_lengths, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_graph_replay_follows_new_lengths_and_scores(dtype) -> None:
    q_len_per_req = 4
    logits, seq_lens, row_lengths = _decode_case(
        [9000, 30, 70_000], q_len_per_req, dtype, seed=11
    )
    out = torch.empty(logits.shape[0], 2048, dtype=torch.int32, device="cuda")
    gvr_topk.gvr_decode_topk(
        logits,
        seq_lens,
        q_len_per_req=q_len_per_req,
        max_seq_len=WIDTH,
        out=out,
        deterministic=False,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gvr_topk.gvr_decode_topk(
            logits,
            seq_lens,
            q_len_per_req=q_len_per_req,
            max_seq_len=WIDTH,
            out=out,
            deterministic=False,
        )
    for seed, lengths in ((12, [100_000, 2200, 4]), (13, [WIDTH, WIDTH, 2049])):
        seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        row_lengths = gvr_topk.causal_row_lengths(seq_lens, q_len_per_req).clamp_min(0)
        _fill(logits, row_lengths, seed)
        graph.replay()
        _check(logits, row_lengths, out)


def test_deterministic_decode_across_batches_and_graph_replay(pdl_mode) -> None:
    """The same request must keep its logical order across GVR routes."""
    q_len, width, topk = 6, 200_000, 2048
    seq_lens = torch.tensor(
        [width, 0, 1, 5, topk, topk + 1, 8192, width - 1, 4096],
        dtype=torch.int32,
        device="cuda",
    )
    # Repeated values straddle the cutoff. Poison padding so any out-of-window
    # read competes with the highest valid scores.
    columns = torch.arange(width, device="cuda", dtype=torch.int32)
    scores = ((columns * 37) % 127).float()
    logits = torch.empty(seq_lens.numel() * q_len, width, device="cuda")
    out = torch.empty(logits.shape[0], topk, device="cuda", dtype=torch.int32)

    def fill_and_reference():
        ends = gvr_topk.causal_row_lengths(seq_lens, q_len).clamp_min(0)
        valid = columns < ends[:, None]
        logits.copy_(torch.where(valid, scores, torch.inf))
        # An 8192-key request has alternating signed zeros at the cutoff.
        zeros = logits[6 * q_len : 7 * q_len, : 8192 - q_len]
        zeros.zero_()
        zeros[:, ::2] = -0.0
        order = logits.masked_fill(~valid, -torch.inf).argsort(
            dim=1, descending=True, stable=True
        )
        chosen = order[:, :topk].sort(dim=1).values
        return torch.where(chosen < ends[:, None], chosen, -1).int()

    def select(batch):
        rows = batch * q_len
        return gvr_topk.gvr_decode_topk(
            logits[:rows],
            seq_lens[:batch],
            q_len_per_req=q_len,
            max_seq_len=width,
            out=out[:rows],
            deterministic=True,
        )

    expected = fill_and_reference()
    with kernel_warmup(enabled=True):
        select(8)
    with assert_no_cute_compile():
        for batch in (1, 4, 8):
            assert torch.equal(select(batch), expected[: batch * q_len])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            select(8)
        for length in (width, topk + 1, 0, width - 7):
            seq_lens[0] = length
            expected = fill_and_reference()
            graph.replay()
            assert torch.equal(out[: 8 * q_len], expected[: 8 * q_len])
        # A ninth request has no decode plan and uses the prefill fallback.
        compile_monitor.mark_serving()
        try:
            assert torch.equal(select(9), expected)
            assert logits[6 * q_len, : 8192 - q_len : 2].signbit().all()
        finally:
            compile_monitor.reopen_startup(())


def _prefill_case(starts, lengths, dtype: torch.dtype, seed: int):
    """Logits rows of ``WIDTH`` columns with scores in ``[start, start + length)``."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.full((len(starts), WIDTH), float("inf"), device="cuda")
    for row, (start, length) in enumerate(zip(starts, lengths)):
        scores = torch.randn(length, generator=generator, device="cuda")
        logits[row, start : start + length] = scores
    row_starts = torch.tensor(starts, dtype=torch.int32, device="cuda")
    row_ends = row_starts + torch.tensor(lengths, dtype=torch.int32, device="cuda")
    return logits.to(dtype), row_starts, row_ends


def _prefill_select(logits, row_starts, row_ends, topk: int) -> torch.Tensor:
    out = torch.full(
        (logits.shape[0], topk), 0x5A5A5A5A, dtype=torch.int32, device="cuda"
    )
    return gvr_topk.gvr_prefill_topk(
        logits,
        row_starts,
        row_ends,
        max_row_keys=int((row_ends - row_starts).max()),
        out=out,
        deterministic=False,
    )


def _prefill_check(logits, row_starts, row_ends, out) -> None:
    starts = row_starts.tolist()
    lengths = (row_ends - row_starts).tolist()
    for row, (start, length) in enumerate(zip(starts, lengths)):
        _check(
            logits[row : row + 1, start:], torch.tensor([length]), out[row : row + 1]
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("topk", [512, 2048])
def test_prefill_selects_the_top_of_each_range(dtype, topk) -> None:
    starts = [0, 7, 1000, 4096, 50_000, 3]
    lengths = [5, topk, topk + 1, 40_000, WIDTH - 50_000, WIDTH - 3]
    logits, row_starts, row_ends = _prefill_case(starts, lengths, dtype, seed=topk)
    out = _prefill_select(logits, row_starts, row_ends, topk)
    _prefill_check(logits, row_starts, row_ends, out)


@pytest.mark.parametrize("deterministic", [False, True], ids=["ordinary", "det"])
def test_prefill_rows_of_at_most_k_keys_take_the_identity(deterministic) -> None:
    # Short rows of either mode return their window at once, from any start,
    # while the longer rows of the same launch select (sorted when deterministic).
    topk = 2048
    starts = [0, 3, 17, 1001, 0, 5]
    lengths = [0, 1, topk - 1, topk, topk + 1, 40_000]
    logits, row_starts, row_ends = _prefill_case(
        starts, lengths, torch.float32, seed=29
    )
    previous = pdl_enabled()
    pdl_enabled(previous and not deterministic)
    try:
        out = torch.full(
            (len(starts), topk), 0x5A5A5A5A, dtype=torch.int32, device="cuda"
        )
        gvr_topk.gvr_prefill_topk(
            logits,
            row_starts,
            row_ends,
            max_row_keys=WIDTH,
            out=out,
            deterministic=deterministic,
        )
    finally:
        pdl_enabled(previous)
    _prefill_check(logits, row_starts, row_ends, out)
    if deterministic:
        for row in (4, 5):
            assert torch.equal(out[row], out[row].sort().values), row


@pytest.mark.parametrize(
    "dtype,deterministic",
    [(torch.float32, False), (torch.float32, True), (torch.bfloat16, False)],
)
@pytest.mark.parametrize("rows", [8, 64])
def test_prefill_rows_near_the_sample_capacity_select_exactly(
    dtype, deterministic, rows
) -> None:
    # A tier-0 plan (a block-table-wide envelope) on both sides of the small-dense
    # sample's bounds: 2K and 4K keys, and the 16K sample capacity.
    topk = 2048
    lengths = [2 * topk + 1, 4 * topk - 1, 4 * topk, 4 * topk + 1, 16384, 16385]
    lengths = (lengths + [topk, 3 * topk])[: min(rows, 8)] * (rows // 8)
    starts = [(31 * row) % 97 for row in range(rows)]
    logits, row_starts, row_ends = _prefill_case(starts, lengths, dtype, seed=rows)
    previous = pdl_enabled()
    pdl_enabled(previous and not deterministic)
    try:
        out = torch.full((rows, topk), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
        gvr_topk.gvr_prefill_topk(
            logits,
            row_starts,
            row_ends,
            max_row_keys=WIDTH,
            out=out,
            deterministic=deterministic,
        )
    finally:
        pdl_enabled(previous)
    _prefill_check(logits, row_starts, row_ends, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_warmup_compiles_every_plan(dtype, pdl_mode) -> None:
    logits, row_starts, row_ends = _prefill_case([0, 0], [2100, 3000], dtype, seed=3)
    with kernel_warmup(enabled=True):
        _prefill_select(logits, row_starts, row_ends, 2048)
    with assert_no_cute_compile():
        # A prefill with only short rows must find its launcher during capture.
        scores, starts, ends = _prefill_case([0, 1], [0, 15], dtype, seed=17)
        short_out = torch.empty(2, 2048, dtype=torch.int32, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gvr_topk.gvr_prefill_topk(
                scores,
                starts,
                ends,
                max_row_keys=15,
                out=short_out,
                deterministic=False,
            )
        graph.replay()
        _prefill_check(scores, starts, ends, short_out)
        # Row counts within a wave, within two waves and past them; longest
        # rows in each width bucket, and BF16 rows strided past 64K.
        for rows, length in ((3, 2500), (200, 9000), (400, 30_000), (40, WIDTH)):
            starts = [row % 7 for row in range(rows)]
            lengths = [length - row % 7 - row for row in range(rows)]
            logits, row_starts, row_ends = _prefill_case(
                starts, lengths, dtype, seed=rows
            )
            out = _prefill_select(logits, row_starts, row_ends, 2048)
            for row in (0, rows // 2, rows - 1):
                _prefill_check(
                    logits[row : row + 1],
                    row_starts[row : row + 1],
                    row_ends[row : row + 1],
                    out[row : row + 1],
                )


def test_kpool_prefill_warms_gvr_for_first_serving_decode(monkeypatch):
    from ops.test_kpool_select import (
        _DIM,
        _KV_PAGE,
        _PAGE,
        _POOL,
        _assert_selection,
        _reference,
        _setup,
    )
    from tokenspeed_kernel.ops.attention.kpool import (
        kpool_decode_topk,
        kpool_prefill_topk,
    )

    # An aggregate worker with graphs disabled may only execute prefill at startup.
    k = 256
    q, cache, pooled_k, weights, lengths, index_table, kv_table = _setup(
        [4101], seed=55
    )
    geometry = dict(
        pool_size=_POOL,
        page_size=_PAGE,
        kv_page_size=_KV_PAGE,
        topk_pools=k,
        softmax_scale=_DIM**-0.5,
    )
    with kernel_warmup(enabled=True):
        kpool_prefill_topk(
            q,
            cache,
            weights,
            lengths - 1,
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            index_table,
            kv_table,
            **geometry,
        )
    monkeypatch.setattr(compile_monitor, "_serving", False)
    compile_monitor.mark_serving()
    with assert_no_cute_compile():
        actual = kpool_decode_topk(
            q, cache, weights, lengths, index_table, kv_table, **geometry
        )
    expected = _reference(
        q,
        pooled_k,
        weights,
        lengths,
        torch.zeros_like(lengths),
        index_table,
        kv_table,
        topk=k,
    )
    _assert_selection(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_graph_replay_follows_changed_ranges(dtype, pdl_mode):
    topk = 512
    logits, starts, ends = _prefill_case([0, 5, 31], [0, 512, 31000], dtype, seed=1)
    out = torch.empty((3, topk), dtype=torch.int32, device="cuda")

    def select():
        return gvr_topk.gvr_prefill_topk(
            logits, starts, ends, max_row_keys=WIDTH, out=out, deterministic=False
        )

    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    for new_starts, lengths in (
        ([3, 19, 1], [12000, 512, 0]),
        ([0, 0, 13], [1, 18000, 27000]),
    ):
        scores, ks, ke = _prefill_case(new_starts, lengths, dtype, seed=lengths[0])
        logits.copy_(scores)
        starts.copy_(ks)
        ends.copy_(ke)
        graph.replay()
        _prefill_check(logits, starts, ends, out)
