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

"""GFX950 Gluon KPool prefill: the multi-row plan scorer, the selected-pool
emit pass, and the one-window selection built from them."""

from __future__ import annotations

import pytest
import tokenspeed_kernel.ops.attention.kpool as attention
import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.numerics.torch.attention.kpool import torch_kpool_select
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 (GFX950) is required for Gluon KPool integration tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.kpool import gluon as kpool_select  # isort: skip
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import sparse_mla  # isort: skip
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (  # isort: skip
    gluon_dsa_kpool_prefill_plan_logits_gfx950 as score_plan_logits,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.standard_cache_logits import (  # isort: skip
    gluon_kpool_prefill_topk_fp8_plan_gfx950 as plan_kernel,
)

_DEVICE = "cuda"
_HEADS = 32
_DIM = 128
_PAGE = 16
_POOL = 4
_KV_PAGE = 64
_ROW_BYTES = _DIM + 4
_TOPK = 512
_SCALE = _DIM**-0.5
_FP8_MAX = 448.0


class _Cache:
    """Packed FP8 pages ``page_stride`` bytes apart; the first ``first_page``
    pages of the storage stay unused, so the pages can sit past 2**31 bytes."""

    def __init__(
        self, num_pages: int, *, page_stride: int, first_page: int, seed: int
    ) -> None:
        generator = torch.Generator(device=_DEVICE).manual_seed(seed)
        total_pages = first_page + num_pages
        storage = torch.zeros(
            (total_pages * page_stride,), dtype=torch.uint8, device=_DEVICE
        )
        self.view = storage.view(total_pages, page_stride)[:, : _PAGE * _ROW_BYTES]
        values = torch.randn(
            (num_pages, _PAGE, _DIM), device=_DEVICE, generator=generator
        )
        self.scales = values.abs().amax(-1).clamp_min(1.0e-4) / _FP8_MAX
        self.fp8 = (values / self.scales[..., None]).to(torch.float8_e4m3fn)
        used = self.view[first_page:]
        used[:, : _PAGE * _DIM].copy_(self.fp8.view(torch.uint8).view(num_pages, -1))
        used[:, _PAGE * _DIM :].copy_(
            self.scales.contiguous().view(torch.uint8).view(num_pages, -1)
        )
        self.first_slot = first_page * _PAGE

    def keys(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """FP8 values (as FP32) and FP32 scales of physical ``slots``."""
        local = slots.long() - self.first_slot
        return (
            self.fp8.view(-1, _DIM)[local].float(),
            self.scales.view(-1)[local],
        )


def _plan(
    cache: _Cache, prefixes: tuple[int, ...], query: int, *, seed: int
) -> dict[str, torch.Tensor | int]:
    """A request-major plan over shuffled physical pages and its query rows."""
    generator = torch.Generator(device=_DEVICE).manual_seed(seed)
    pages = cache.view.shape[0] - cache.first_slot // _PAGE
    order = torch.randperm(pages, device=_DEVICE, generator=generator)
    slots, starts, ends, causal, req_ids = [], [], [], [], []
    workspace = page = 0
    for request, prefix in enumerate(prefixes):
        pools = (prefix + query) // _POOL
        logical = torch.arange(pools, device=_DEVICE)
        physical = order[page + logical // _PAGE] + cache.first_slot // _PAGE
        slots.append(physical * _PAGE + logical % _PAGE)
        row_causal = torch.arange(query, device=_DEVICE, dtype=torch.int32) + prefix + 1
        causal.append(row_causal)
        starts.append(torch.full_like(row_causal, workspace))
        ends.append(workspace + row_causal // _POOL)
        req_ids.append(torch.full_like(row_causal, request))
        workspace += pools
        page += pools // _PAGE + 1
    assert page <= pages
    tokens = len(prefixes) * query
    q = (
        torch.randn((tokens, _HEADS, _DIM), device=_DEVICE, generator=generator) * 0.3
    ).to(torch.bfloat16)
    weights = torch.randn((tokens, _HEADS), device=_DEVICE, generator=generator)
    return {
        "q": q,
        "weights": weights,
        "pool_workspace_slots": torch.cat(slots).contiguous(),
        "row_starts": torch.cat(starts).contiguous(),
        "row_ends": torch.cat(ends).int().contiguous(),
        "causal_lens": torch.cat(causal).contiguous(),
        "req_ids": torch.cat(req_ids).contiguous(),
        "max_num_pools": max((prefix + query) // _POOL for prefix in prefixes),
    }


def _assert_window_matches(
    cache: _Cache,
    plan: dict,
    rows: slice,
    logits: torch.Tensor,
    local_ends: torch.Tensor,
    *,
    pool_offset: int,
    window_cols: int,
) -> None:
    """Each row's window equals ``(sum_h w * relu(q . k) * key scale) * scale``.

    FP8 keys times BF16 queries are exact in FP32, so only the summation
    order differs from the kernel."""
    starts = plan["row_starts"][rows]
    counts = (plan["row_ends"][rows] - starts - pool_offset).clamp(0, window_cols)
    assert torch.equal(local_ends, counts.int())
    for row in range(logits.shape[0]):
        count = int(counts[row])
        if count == 0:
            continue
        first = int(starts[row]) + pool_offset
        values, scales = cache.keys(plan["pool_workspace_slots"][first : first + count])
        q = plan["q"][rows][row].float()
        weights = plan["weights"][rows][row]
        expected = ((q @ values.T).relu() * weights[:, None]).sum(0) * scales * _SCALE
        torch.testing.assert_close(
            logits[row, :count],
            expected,
            rtol=1.0e-5,
            atol=1.0e-5 * float(expected.abs().max()),
        )


def _score(plan: dict, cache: _Cache, rows: slice, out, *, pool_offset, ordered):
    local_ends = torch.empty((out.shape[0],), dtype=torch.int32, device=_DEVICE)
    score_plan_logits(
        plan["q"][rows],
        cache.view,
        plan["weights"][rows],
        plan["pool_workspace_slots"],
        plan["row_starts"][rows],
        plan["row_ends"][rows],
        pool_size=_POOL,
        page_size=_PAGE,
        pool_offset=pool_offset,
        window_cols=out.shape[1],
        softmax_scale=_SCALE,
        ordered_head_fold=ordered,
        out=out,
        row_ends_out=local_ends,
    )
    return local_ends


def test_plan_scorer_reuses_its_kernel_across_rows_prefixes_and_windows() -> None:
    """Row counts, row offsets, window offsets and widths follow the batch,
    and with them the launch's chunk width and splits, so none of them may
    compile the scorer again; rows of different requests share program
    blocks."""
    cache = _Cache(200, page_stride=23296, first_page=0, seed=3)
    plan = _plan(cache, (3000, 77, 9000), 45, seed=4)
    for ordered in (False, True):
        out = torch.empty((8, 64), device=_DEVICE)
        _score(plan, cache, slice(0, 8), out, pool_offset=0, ordered=ordered)

    with assert_no_triton_compile(plan_kernel):
        for case, (rows, pool_offset, width, ordered) in enumerate(
            (
                (slice(0, 135), 0, 4096, False),
                (slice(3, 50), 37, 173, False),
                (slice(44, 47), 512, 2048, True),
                (slice(1, 2), 2000, 64, False),
                (slice(90, 135), 1024, 8192, False),
                (slice(17, 120), 0, 2048, True),
            )
        ):
            out = torch.full(
                (rows.stop - rows.start, width), float("nan"), device=_DEVICE
            )
            local_ends = _score(
                plan, cache, rows, out, pool_offset=pool_offset, ordered=ordered
            )
            _assert_window_matches(
                cache,
                plan,
                rows,
                out,
                local_ends,
                pool_offset=pool_offset,
                window_cols=width,
            )
            # Columns past a row's window keep their contents.
            for row in range(out.shape[0]):
                assert out[row, int(local_ends[row]) :].isnan().all(), case


def test_plan_scorer_scores_are_bitwise_equal_across_chunk_widths() -> None:
    """The launch's chunk width and splits follow the row count (few rows over
    a short window take narrow chunks to occupy every CU), but a row's scores
    do not depend on the rows launched with it, and no width compiles the
    scorer again."""
    cache = _Cache(140, page_stride=23296, first_page=0, seed=9)
    plan = _plan(cache, (6000,), 2048, seed=10)
    width = 2048
    cols = plan["pool_workspace_slots"].numel()
    units = sparse_mla._device_compute_units(torch.cuda.current_device())
    row_sets = (slice(0, 2048), slice(2040, 2048), slice(1000, 1100))
    chunk_widths = {
        sparse_mla._kpool_plan_layout(
            triton.cdiv(rows.stop - rows.start, 8), cols, units
        )[0]
        for rows in row_sets
    }
    assert len(chunk_widths) == len(row_sets), chunk_widths
    for ordered in (False, True):
        out = torch.empty((8, 64), device=_DEVICE)
        _score(plan, cache, slice(0, 8), out, pool_offset=0, ordered=ordered)

    with assert_no_triton_compile(plan_kernel):
        for ordered in (False, True):
            full = torch.zeros((2048, width), device=_DEVICE)
            _score(plan, cache, row_sets[0], full, pool_offset=0, ordered=ordered)
            for rows in row_sets[1:]:
                part = torch.zeros((rows.stop - rows.start, width), device=_DEVICE)
                local_ends = _score(
                    plan, cache, rows, part, pool_offset=0, ordered=ordered
                )
                _assert_window_matches(
                    cache,
                    plan,
                    rows,
                    part,
                    local_ends,
                    pool_offset=0,
                    window_cols=width,
                )
                assert torch.equal(part, full[rows]), (rows, ordered)


def test_plan_scorer_addresses_cache_and_logits_past_2_31() -> None:
    """The pages sit past 2**31 bytes of the cache view and the last logits
    row starts past 2**31 elements, so both take 64-bit offsets."""
    page_stride = 23296
    first_page = 2**31 // page_stride + 1
    cache = _Cache(64, page_stride=page_stride, first_page=first_page, seed=5)
    plan = _plan(cache, (2500,), 3, seed=6)
    rows, width = 3, 1024
    stride = 2**30 + 64
    assert (rows - 1) * stride > 2**31
    storage = torch.empty(((rows - 1) * stride + width,), device=_DEVICE)
    out = torch.as_strided(storage, (rows, width), (stride, 1))
    local_ends = _score(plan, cache, slice(0, rows), out, pool_offset=0, ordered=False)
    _assert_window_matches(
        cache, plan, slice(0, rows), out, local_ends, pool_offset=0, window_cols=width
    )


def _emit_reference(
    logits: torch.Tensor, positions: torch.Tensor, lens: torch.Tensor
) -> torch.Tensor:
    ranks = torch.arange(positions.shape[1], device=_DEVICE)
    valid = (ranks < lens[:, None]) & (positions >= 0)
    scores = logits.gather(1, positions.clamp_min(0).long())
    return torch.where(valid & scores.isfinite(), positions, -1)


def _emit_case(logits: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = logits.shape
    generator = torch.Generator(device=_DEVICE).manual_seed(seed)
    for row in range(rows):
        logits[row].copy_(torch.randn(width, generator=generator, device=_DEVICE))
    positions = (
        torch.rand((rows, width), generator=generator, device=_DEVICE)
        .argsort(dim=1)[:, :_TOPK]
        .int()
    )
    # Non-finite scores, -1 padding and short selections all drop out.
    for row, value in enumerate((float("nan"), float("inf"), -float("inf"))):
        if row < rows:
            logits[row, positions[row, 5]] = value
    positions[:, -3:] = -1
    lens = torch.randint(
        0, _TOPK + 1, (rows,), generator=generator, device=_DEVICE, dtype=torch.int32
    )
    lens[0] = _TOPK
    return positions, lens


def test_emit_selected_pools_matches_reference_without_recompiling() -> None:
    def run(rows: int, width: int, seed: int) -> None:
        logits = torch.empty((rows, width), device=_DEVICE)
        positions, lens = _emit_case(logits, seed)
        out = torch.empty((rows, _TOPK), dtype=torch.int32, device=_DEVICE)
        kpool_select._emit_selected_pools(logits, positions, lens, out)
        assert torch.equal(out, _emit_reference(logits, positions, lens))

    run(3, 1024, 0)
    with assert_no_triton_compile(kpool_select._kpool_emit_selected_pools_kernel):
        for seed, (rows, width) in enumerate(((5, 4096), (17, 65536), (1, 2048)), 1):
            run(rows, width, seed)


def test_emit_selected_pools_rows_past_2_31_logits_elements() -> None:
    rows, width = 3, 4096
    stride = 2**30 + 16
    assert (rows - 1) * stride > 2**31
    storage = torch.empty(((rows - 1) * stride + width,), device=_DEVICE)
    logits = torch.as_strided(storage, (rows, width), (stride, 1))
    positions, lens = _emit_case(logits, 7)
    out = torch.empty((rows, _TOPK), dtype=torch.int32, device=_DEVICE)
    kpool_select._emit_selected_pools(logits, positions, lens, out)
    assert torch.equal(out, _emit_reference(logits, positions, lens))


def _row_sets(result: tuple[torch.Tensor, torch.Tensor]) -> list[list[int]]:
    slots, lens = result
    return [sorted(slots[row, : int(lens[row])].tolist()) for row in range(len(lens))]


@pytest.mark.parametrize("max_logits_bytes", (None, 3 * (8192 + _TOPK) * 4))
def test_one_window_selection_matches_reference_across_prefill_shapes(
    max_logits_bytes: int | None,
) -> None:
    """Planned selection over prefixes past the deterministic sort matches
    the reference, row tiles or not, without compiling the scorer or the
    emit pass again."""
    cache = _Cache(1400, page_stride=23296, first_page=0, seed=8)
    kv_table = torch.arange(32 * 1024, dtype=torch.int32, device=_DEVICE).view(4, -1)

    def run(prefixes: tuple[int, ...], query: int, seed: int) -> None:
        plan = _plan(cache, prefixes, query, seed=seed)
        tokens = plan["q"].shape[0]
        index_table = None
        # The reference addresses pools through a page table: rebuild it from
        # the plan's request-major slots.
        pages = []
        start = 0
        for prefix in prefixes:
            pools = (prefix + query) // _POOL
            slots = plan["pool_workspace_slots"][start : start + pools]
            pages.append(slots[::_PAGE] // _PAGE)
            start += pools
        width = max(len(p) for p in pages)
        index_table = torch.stack(
            [torch.nn.functional.pad(p, (0, width - len(p))) for p in pages]
        ).int()
        dequantized = torch.zeros(
            (cache.view.shape[0] * _PAGE, _DIM), device=_DEVICE, dtype=torch.float32
        )
        values, scales = cache.keys(
            torch.arange(cache.first_slot, cache.view.shape[0] * _PAGE, device=_DEVICE)
        )
        dequantized[cache.first_slot :] = values * scales[:, None]
        query_start_loc = torch.arange(
            len(prefixes) + 1, dtype=torch.int32, device=_DEVICE
        ).mul_(query)
        positions = plan["causal_lens"] - 1
        expected = torch_kpool_select(
            plan["q"],
            dequantized,
            plan["weights"],
            plan["causal_lens"],
            plan["req_ids"],
            index_table,
            kv_table,
            topk=_TOPK,
            pool_size=_POOL,
            index_page_size=_PAGE,
            kv_page_size=_KV_PAGE,
            scale=_SCALE,
            apply_relu=True,
        )
        actual = kpool_select.gluon_kpool_prefill_topk_fp8_gfx950(
            plan["q"],
            cache.view,
            plan["weights"],
            positions,
            query_start_loc,
            index_table,
            kv_table,
            pool_size=_POOL,
            page_size=_PAGE,
            kv_page_size=_KV_PAGE,
            topk_pools=_TOPK,
            softmax_scale=_SCALE,
            req_ids=plan["req_ids"],
            causal_lens=plan["causal_lens"],
            pool_workspace_slots=plan["pool_workspace_slots"],
            row_starts=plan["row_starts"],
            row_ends=plan["row_ends"],
            max_num_pools=plan["max_num_pools"],
            max_logits_bytes=max_logits_bytes,
        )
        assert torch.equal(actual[1], expected[1]), tokens
        assert _row_sets(actual) == _row_sets(expected), tokens

    run((9000,), 5, 10)
    with assert_no_triton_compile(
        plan_kernel, kpool_select._kpool_emit_selected_pools_kernel
    ):
        for seed, (prefixes, query) in enumerate(
            (((20000, 300), 7), ((8300,), 64), ((30000, 1000, 12000), 3)), 11
        ):
            run(prefixes, query, seed)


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
