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

from __future__ import annotations

import pytest
import tokenspeed_kernel.ops.attention.kpool as attention
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 (GFX950) is required for Gluon KPool integration tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.kpool import gluon as kpool_select  # isort: skip

_DEVICE = "cuda"
_TOPK = 512


class _FakeSortKernel:
    def __getitem__(self, grid):
        del grid

        def launch(logits, candidate_lens, values, indices, pool_offset, **kwargs):
            del candidate_lens, pool_offset, kwargs
            values.copy_(logits)
            row = torch.arange(logits.shape[1], dtype=torch.int32, device=logits.device)
            indices.copy_(row.expand_as(indices))

        return launch


def test_short_plan_scoring_keeps_ordered_fold_and_honors_workspace_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, bool, torch.Tensor, torch.Tensor]] = []

    def fake_plan_scorer(
        q,
        pooled_k_cache,
        weights,
        pool_workspace_slots,
        row_starts,
        row_ends,
        **kwargs,
    ):
        del pooled_k_cache, weights, pool_workspace_slots
        calls.append(
            (
                q.shape[0],
                kwargs["ordered_head_fold"],
                row_starts.clone(),
                row_ends.clone(),
            )
        )
        logits = kwargs["out"]
        logits.copy_(
            torch.arange(logits.shape[1], dtype=torch.float32).expand_as(logits)
        )
        kwargs["row_ends_out"].fill_(513)
        return logits, kwargs["row_ends_out"]

    monkeypatch.setattr(
        kpool_select,
        "gluon_dsa_kpool_prefill_plan_logits_gfx950",
        fake_plan_scorer,
    )
    monkeypatch.setattr(kpool_select, "_kpool_sort_topk_kernel", _FakeSortKernel())

    tokens = 3
    q = torch.empty((tokens, 32, 128), dtype=torch.bfloat16)
    weights = torch.empty((tokens, 32), dtype=torch.float32)
    cache = torch.empty((1, 16, 132), dtype=torch.uint8)
    pool_workspace_slots = torch.arange(1539, dtype=torch.int64)
    row_starts = torch.tensor((0, 513, 1026), dtype=torch.int32)
    row_ends = row_starts + 513
    causal_lens = torch.full((tokens,), 513 * 4, dtype=torch.int32)
    req_ids = torch.arange(tokens, dtype=torch.int32)
    index_block_table = torch.zeros((tokens, 1), dtype=torch.int32)
    window_width = 1024
    one_row_cap = (3 * window_width) * torch.float32.itemsize + 4

    result = kpool_select._select_pools_chunked_gluon(
        q,
        cache,
        weights,
        causal_lens,
        req_ids,
        index_block_table,
        pool_workspace_slots=pool_workspace_slots,
        row_starts=row_starts,
        row_ends=row_ends,
        pool_size=4,
        page_size=16,
        topk_pools=512,
        softmax_scale=128**-0.5,
        max_num_pools=513,
        chunk_pools=8192,
        max_logits_bytes=one_row_cap,
        score_logits=kpool_select.gluon_dsa_kpool_prefill_logits_gfx950,
        score_plan_logits=(kpool_select.gluon_dsa_kpool_prefill_plan_logits_gfx950),
        logical_topk=kpool_select.gluon_dsa_logical_topk_gfx950,
    )

    assert result.shape == (tokens, 512)
    assert [call[0] for call in calls] == [1, 1, 1]
    assert all(call[1] for call in calls)
    assert torch.equal(calls[0][2], row_starts[:1])
    assert torch.equal(calls[-1][3], row_ends[-1:])


def test_no_plan_scoring_uses_table_addressing(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_table_scorer(
        q,
        pooled_k_cache,
        weights,
        causal_lens,
        req_ids,
        index_block_table,
        **kwargs,
    ):
        del pooled_k_cache, weights
        captured.update(
            q=q,
            causal_lens=causal_lens,
            req_ids=req_ids,
            index_block_table=index_block_table,
            ordered_head_fold=kwargs["ordered_head_fold"],
        )
        logits = kwargs["out"]
        logits.copy_(
            torch.arange(logits.shape[1], dtype=torch.float32).expand_as(logits)
        )
        kwargs["row_ends_out"].fill_(513)
        return logits, kwargs["row_ends_out"]

    def unexpected_plan_scorer(*args, **kwargs):
        raise AssertionError("no-plan selection used the physical-slot scorer")

    monkeypatch.setattr(
        kpool_select,
        "gluon_dsa_kpool_prefill_logits_gfx950",
        fake_table_scorer,
    )
    monkeypatch.setattr(
        kpool_select,
        "gluon_dsa_kpool_prefill_plan_logits_gfx950",
        unexpected_plan_scorer,
    )
    monkeypatch.setattr(kpool_select, "_kpool_sort_topk_kernel", _FakeSortKernel())

    q = torch.empty((1, 32, 128), dtype=torch.bfloat16)
    cache = torch.empty((1, 16, 132), dtype=torch.uint8)
    weights = torch.empty((1, 32), dtype=torch.float32)
    causal_lens = torch.tensor((513 * 4,), dtype=torch.int32)
    req_ids = torch.zeros(1, dtype=torch.int32)
    index_block_table = torch.zeros((1, 33), dtype=torch.int32)
    result = kpool_select._select_pools_chunked_gluon(
        q,
        cache,
        weights,
        causal_lens,
        req_ids,
        index_block_table,
        pool_size=4,
        page_size=16,
        topk_pools=512,
        softmax_scale=128**-0.5,
        max_num_pools=513,
        chunk_pools=8192,
        max_logits_bytes=None,
        score_logits=kpool_select.gluon_dsa_kpool_prefill_logits_gfx950,
        score_plan_logits=(kpool_select.gluon_dsa_kpool_prefill_plan_logits_gfx950),
        logical_topk=kpool_select.gluon_dsa_logical_topk_gfx950,
    )

    assert result.shape == (1, 512)
    assert captured["q"].data_ptr() == q.data_ptr()
    assert torch.equal(captured["causal_lens"], causal_lens)
    assert torch.equal(captured["req_ids"], req_ids)
    assert captured["index_block_table"] is index_block_table
    assert captured["ordered_head_fold"] is True


@pytest.mark.parametrize(
    ("max_num_pools", "chunk_pools", "expected"),
    ((2048, 8192, True), (2049, 8192, False), (2048, 1024, False)),
)
def test_ordered_fold_is_limited_to_short_single_windows(
    max_num_pools: int,
    chunk_pools: int,
    expected: bool,
) -> None:
    width = kpool_select._normalized_window_width(
        max_num_pools,
        chunk_pools,
        512,
    )

    assert (
        kpool_select._uses_deterministic_single_window_sort(
            max_num_pools=max_num_pools,
            window_width=width,
        )
        is expected
    )


def test_public_kpool_prefill_dispatch_forwards_complete_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}
    expected = (object(), object())

    class FakeKernel:
        name = "fake_kpool_prefill"

        def __call__(self, **kwargs):
            captured["kwargs"] = kwargs
            return expected

    def fake_select_kernel(*args, **kwargs):
        captured["selection"] = (args, kwargs)
        return FakeKernel()

    monkeypatch.setattr(attention, "select_kernel", fake_select_kernel)
    q = torch.empty((1, 32, 128), dtype=torch.bfloat16)
    weights = torch.empty((1, 32), dtype=torch.float32)
    cache = torch.empty((1, 16, 132), dtype=torch.uint8)
    positions = torch.zeros(1, dtype=torch.int32)
    query_start_loc = torch.tensor((0, 1), dtype=torch.int32)
    table = torch.zeros((1, 1), dtype=torch.int32)
    req_ids = torch.zeros(1, dtype=torch.int32)
    causal_lens = torch.ones(1, dtype=torch.int32)
    pool_workspace_slots = torch.zeros(1, dtype=torch.int64)
    row_starts = torch.zeros(1, dtype=torch.int32)
    row_ends = torch.ones(1, dtype=torch.int32)

    actual = attention.kpool_prefill_topk(
        q,
        cache,
        weights,
        positions,
        query_start_loc,
        table,
        table,
        pool_size=4,
        page_size=16,
        kv_page_size=64,
        topk_pools=512,
        softmax_scale=128**-0.5,
        req_ids=req_ids,
        causal_lens=causal_lens,
        pool_workspace_slots=pool_workspace_slots,
        row_starts=row_starts,
        row_ends=row_ends,
        max_num_pools=1,
        max_logits_bytes=4096,
    )

    assert actual is expected
    traits = captured["selection"][1]["traits"]
    assert traits["index_heads"] == 32
    assert traits["topk_pools"] == 512
    assert traits["has_prefill_plan"] is True
    forwarded = captured["kwargs"]
    assert forwarded["pool_workspace_slots"] is pool_workspace_slots
    assert forwarded["row_starts"] is row_starts
    assert forwarded["row_ends"] is row_ends
    assert forwarded["max_logits_bytes"] == 4096


def _gather_case(
    values: torch.Tensor, *, merge: bool, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fill ``values`` row by row and pick radix-style selections from it.

    Each row selects distinct columns, ends with -1 padding, and keeps a
    random prefix of them valid; merges also carry pool-id payloads.
    """
    rows, width = values.shape
    gen = torch.Generator(device=_DEVICE).manual_seed(seed)
    for row in range(rows):
        values[row].copy_(torch.randn(width, generator=gen, device=_DEVICE))
    positions = (
        torch.rand((rows, width), generator=gen, device=_DEVICE)
        .argsort(dim=1)[:, :_TOPK]
        .to(torch.int32)
    )
    positions[:, -3:] = -1
    lens = torch.randint(
        0, _TOPK + 1, (rows,), generator=gen, device=_DEVICE, dtype=torch.int32
    )
    lens[0] = _TOPK
    payloads = None
    if merge:
        payloads = torch.randint(
            -1, 1 << 20, (rows, width), generator=gen, device=_DEVICE
        ).to(torch.int32)
    return positions, lens, payloads


def _gather_reference(
    values: torch.Tensor,
    positions: torch.Tensor,
    lens: torch.Tensor,
    *,
    payload_offset: int,
    payloads: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ranks = torch.arange(_TOPK, device=values.device)
    valid = ranks < lens[:, None]
    positions = torch.where(valid, positions.long(), 0)
    valid &= positions >= 0
    columns = positions.clamp_min(0)
    if payloads is None:
        payload = positions + payload_offset
    else:
        payload = payloads.gather(1, columns).long()
    valid &= payload >= 0
    return (
        torch.where(valid, values.gather(1, columns), -torch.inf),
        torch.where(valid, payload, -1).to(torch.int32),
    )


def _assert_gather_matches(
    values: torch.Tensor, *, payload_offset: int, merge: bool, seed: int
) -> None:
    positions, lens, payloads = _gather_case(values, merge=merge, seed=seed)
    actual = kpool_select._gather_gluon_topk(
        values,
        positions,
        lens,
        topk=_TOPK,
        payload_offset=payload_offset,
        payloads=payloads,
    )
    expected = _gather_reference(
        values, positions, lens, payload_offset=payload_offset, payloads=payloads
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_gather_topk_reuses_its_kernel_across_windows() -> None:
    """Window widths and pool offsets follow the batch's longest prefix, so a
    new window must not compile the gather again."""

    def run(width: int, payload_offset: int, *, merge: bool, seed: int) -> None:
        values = torch.empty((5, width), device=_DEVICE)
        _assert_gather_matches(
            values, payload_offset=payload_offset, merge=merge, seed=seed
        )

    # Serving windows are powers of two no narrower than top-k and offsets are
    # multiples of them, so every width and offset is divisible by 16.
    run(2 * _TOPK, 0, merge=False, seed=0)
    run(2 * _TOPK, 0, merge=True, seed=1)
    with assert_no_triton_compile(kpool_select._gather_gluon_topk_kernel):
        for seed, (width, payload_offset) in enumerate(
            ((4096, 4096), (8192, 8192), (8192, 106496), (4096, 188416)), start=2
        ):
            run(width, payload_offset, merge=False, seed=seed)
        run(4096, 0, merge=True, seed=6)


def test_gather_topk_rows_past_2_31_values_elements() -> None:
    """The last row starts past 2**31 elements of the values storage, so row
    offsets must be computed in int64."""
    rows, width = 3, 4096
    stride = 2**30 + 16
    assert (rows - 1) * stride > 2**31
    storage = torch.empty((rows - 1) * stride + width, device=_DEVICE)
    values = torch.as_strided(storage, (rows, width), (stride, 1))
    _assert_gather_matches(values, payload_offset=8192, merge=False, seed=7)
    del storage, values
