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

"""GFX950 FlashInfer-order DSA top-k: one result for each row, ties included.

Every plan that can serve a row selects the keys of ``dsa_tie_rule_topk``
and emits them in ascending position order. The rows put every key in one
top-12-bit bucket, take integer scores, or tie a few keys across the
threshold, so more keys equal the threshold than places remain, and the ties
spread over many 1024-key blocks. Each plan runs 20 times and must give the
same bits each time, and a row gives the same result in every plan and batch size.
Only a caller that requires ``FLASHINFER_TIE_ORDER_FEATURE`` gets these leaves.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
import torch
from dsa_helpers import make_dsa_decode_plan
from utils import (
    assert_warmup_covers,
    dsa_tie_rule_topk,
    is_cdna4,
    launched_constexpr,
    recorded_kernel_launches,
)

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the gfx950 DSA top-k",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    dsa_decode_topk,
    dsa_prefill_topk,
    dsa_topk_tie_order_features,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.profiling import ShapeCapture  # noqa: E402
from tokenspeed_kernel.registry import KernelRegistry  # noqa: E402
from tokenspeed_kernel.selection import NoKernelFoundError  # noqa: E402
from tokenspeed_kernel.traits import FLASHINFER_TIE_ORDER_FEATURE  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
    flashinfer_topk,
    sparse_mla,
    standard_cache_logits,
)

_DEVICE = "cuda"
_TOPK = 2048
_PAGE = 64
_LAUNCHES = 20
_SHAPES = ("bucket", "integers", "pairs")
# Rows whose topk-th key leaves one place to its cutoff keys: offset -> score.
# 1030 % 1024 = 6 comes before 1000 in FlashInfer's order. -0.0 ranks below
# +0.0, so the +0.0 wins.
_CUTOFF_KEYS = {
    "strided": {1000: 1.0, 1030: 1.0},
    "zeros": {5: -0.0, 1500: 0.0, 3000: -0.0},
}
_TIE_ORDER = frozenset({FLASHINFER_TIE_ORDER_FEATURE})
_CUTOFF_PICK = {"strided": 1030, "zeros": 1500}
# The topk - 1 keys above the cutoff, at offsets from _ABOVE_START.
_ABOVE_START = 4096

Launch = Callable[[torch.Tensor, torch.Tensor], None]


def _row_values(shape: str, length: int, generator: torch.Generator) -> torch.Tensor:
    if shape in _CUTOFF_KEYS:
        values = torch.full((length,), -1.0, device=_DEVICE)
        values[_ABOVE_START : _ABOVE_START + _TOPK - 1] = (
            2.0 + torch.arange(_TOPK - 1, device=_DEVICE) / 4096
        )
        for offset, score in _CUTOFF_KEYS[shape].items():
            values[offset] = score
        return values
    if shape == "bucket":
        # 512 values in [10, 10.5), one top-12-bit bucket: dozens of copies each.
        steps = torch.randint(0, 512, (length,), device=_DEVICE, generator=generator)
        return 10.0 + steps.float() / 1024
    if shape == "integers":
        # 64 values: thousands of copies each.
        return torch.randint(
            0, 64, (length,), device=_DEVICE, generator=generator
        ).float()
    # Distinct scores, but three keys share the topk-th score, two past it.
    values = torch.randn(length, device=_DEVICE, generator=generator)
    if length > _TOPK + 1:
        top = torch.topk(values, _TOPK + 2).indices
        values[top[_TOPK - 1 :]] = values[top[_TOPK - 1]].item()
    return values


def _fill(
    logits: torch.Tensor,
    starts: list[int],
    lens: list[int],
    shape: str,
    generator: torch.Generator,
) -> None:
    # +inf outside each row's range, which a selection must never reach.
    logits.fill_(float("inf"))
    for row, (start, length) in enumerate(zip(starts, lens)):
        logits[row, start : start + length] = _row_values(shape, length, generator)


def _reference_positions(
    logits: torch.Tensor, starts: torch.Tensor, lens: torch.Tensor
) -> torch.Tensor:
    """Each row's ``dsa_tie_rule_topk`` over columns ``[start, start + len)``,
    as ascending offsets from ``start`` padded with -1."""
    cols = logits.shape[1]
    starts = starts.long()[:, None]
    columns = (starts + torch.arange(cols, device=_DEVICE)).clamp(max=cols - 1)
    offsets = dsa_tie_rule_topk(logits.gather(1, columns), lens, _TOPK)
    return offsets.to(torch.int32)


def _plans(rows: int, cols: int, is_decode: bool) -> list[sparse_mla._TopKLaunchPlan]:
    """Every plan the dispatch may pick for these rows in some batch."""
    device = torch.device(_DEVICE)
    plans = [sparse_mla._oneblock_launch_plan(cols, is_decode=is_decode)]
    if is_decode and cols > sparse_mla._MULTI_CTA_ONEBLOCK_MAX_COLS:
        block_n = (
            sparse_mla._MULTI_CTA_WIDE_BLOCK_N
            if rows >= sparse_mla._MULTI_CTA_WIDE_MIN_ROWS
            else sparse_mla._MULTI_CTA_BLOCK_N
        )
        plans += [
            sparse_mla._TopKLaunchPlan("multi-cta", block_n=block_n),
            sparse_mla._TopKLaunchPlan("multi-cta-sampled", block_n=block_n),
        ]
    groups = {sparse_mla._residency_safe_homogeneous_groups(rows, cols, device)}
    if not is_decode:
        groups.add(sparse_mla._tuned_prefill_topk2048_groups(rows, cols, _TOPK, device))
    plans += [
        sparse_mla._TopKLaunchPlan(
            "persistent-homogeneous",
            groups_per_row=group,
            block_n=sparse_mla._PERSISTENT_BLOCK_N,
        )
        for group in sorted(groups - {None})
    ]
    dispatched = flashinfer_topk._dsa_topk_plan(
        rows, cols, _TOPK, device, is_decode=is_decode
    )
    assert dispatched in plans, dispatched
    return plans


def _force_plan(
    monkeypatch: pytest.MonkeyPatch, plan: sparse_mla._TopKLaunchPlan
) -> None:
    monkeypatch.setattr(
        flashinfer_topk, "_dsa_topk_plan", lambda *_args, **_kwargs: plan
    )


def _assert_launches_select(
    launch: Launch, expected: torch.Tensor, expected_lens: torch.Tensor, label: str
) -> None:
    """The first launch selects the reference's set in its order; every later
    launch gives the same bits."""
    first = None
    for _ in range(_LAUNCHES):
        out = torch.full_like(expected, -7)
        lens_out = torch.full_like(expected_lens, -7)
        launch(out, lens_out)
        if first is None:
            assert torch.equal(lens_out, expected_lens), label
            assert torch.equal(
                torch.sort(out, dim=1).values, torch.sort(expected, dim=1).values
            ), f"{label}: not the set of the tie rule"
            assert torch.equal(out, expected), f"{label}: not in position order"
            first = out
        else:
            assert torch.equal(out, first), f"{label}: launches differ"


class _Decode:
    """Decode requests of ``q_len_per_req`` causal rows over shuffled block
    tables; the last of several requests holds at most topk keys."""

    def __init__(
        self, reqs: int, q_len_per_req: int, cols: int, shape: str, seed: int
    ) -> None:
        generator = torch.Generator(device=_DEVICE).manual_seed(seed)
        seq_lens = [cols - 61 * req for req in range(reqs)]
        if reqs > 1:
            seq_lens[-1] = _TOPK - 500
        self.q_len_per_req = q_len_per_req
        self.rows = reqs * q_len_per_req
        row_lens = [
            seq_len - (q_len_per_req - 1) + offset
            for seq_len in seq_lens
            for offset in range(q_len_per_req)
        ]
        self.logits = torch.empty((self.rows, cols), device=_DEVICE)
        _fill(self.logits, [0] * self.rows, row_lens, shape, generator)
        self.seq_lens = torch.tensor(seq_lens, device=_DEVICE, dtype=torch.int32)
        self.block_table = torch.stack(
            [
                torch.randperm(cols // _PAGE, device=_DEVICE, generator=generator)
                for _ in range(reqs)
            ]
        ).to(torch.int32)
        lens = torch.tensor(row_lens, device=_DEVICE)
        self.positions = _reference_positions(self.logits, torch.zeros_like(lens), lens)
        positions = self.positions.long()
        reqs_of_rows = torch.arange(self.rows, device=_DEVICE) // q_len_per_req
        pages = self.block_table.long()[
            reqs_of_rows[:, None], positions.clamp(min=0) // _PAGE
        ]
        self.expected = torch.where(
            positions >= 0, pages * _PAGE + positions % _PAGE, -1
        ).to(torch.int32)
        self.expected_lens = lens.clamp(max=_TOPK).to(torch.int32)

    def launch(self, rows: int) -> Launch:
        """The dispatch over the first ``rows`` rows (whole requests)."""
        reqs = rows // self.q_len_per_req

        def run(out: torch.Tensor, lens_out: torch.Tensor) -> None:
            flashinfer_topk._dsa_topk_indices(
                self.logits[:rows],
                self.seq_lens[:reqs],
                self.seq_lens[:reqs],
                block_table=self.block_table[:reqs],
                page_size=_PAGE,
                topk=_TOPK,
                q_len_per_req=self.q_len_per_req,
                out=out,
                lens_out=lens_out,
            )

        return run


class _Prefill:
    """A causal chunk of rows at the end of the context, each from its own
    start column; rows hold more than topk keys."""

    def __init__(self, rows: int, cols: int, shape: str, seed: int) -> None:
        generator = torch.Generator(device=_DEVICE).manual_seed(seed)
        ends = torch.arange(cols - rows + 1, cols + 1, device=_DEVICE)
        starts = torch.randint(0, 1000, (rows,), device=_DEVICE, generator=generator)
        self.logits = torch.empty((rows, cols), device=_DEVICE)
        _fill(
            self.logits,
            starts.tolist(),
            (ends - starts).tolist(),
            shape,
            generator,
        )
        self.row_starts = starts.to(torch.int32)
        self.row_ends = ends.to(torch.int32)
        self.expected = _reference_positions(self.logits, starts, ends - starts)
        self.expected_lens = (ends - starts).clamp(max=_TOPK).to(torch.int32)

    def launch(self, rows: int) -> Launch:
        """The dispatch over the first ``rows`` rows."""

        def run(out: torch.Tensor, lens_out: torch.Tensor) -> None:
            flashinfer_topk._dsa_topk_indices(
                self.logits[:rows],
                self.row_starts[:rows],
                self.row_ends[:rows],
                topk=_TOPK,
                out=out,
                lens_out=lens_out,
            )

        return run

    def compact_final(self, out: torch.Tensor, lens_out: torch.Tensor) -> None:
        # The one-block kernel's compact final pass, which the dispatch takes
        # only on rows wider than the sampled kernel serves.
        sparse_mla._dsa_oneblock_topk_indices(
            self.logits,
            None,
            self.row_starts,
            self.row_ends,
            block_table_cols=None,
            page_size=1,
            topk=_TOPK,
            q_len_per_req=1,
            is_decode=False,
            emit_positions=True,
            flashinfer_ties=True,
            plan=sparse_mla._oneblock_launch_plan(
                sparse_mla._PREFILL_ONEBLOCK_RADIX_MIN_COLS, is_decode=False
            ),
            out=out,
            lens_out=lens_out,
            compile_only=False,
        )
        sparse_mla._sort_topk_rows(
            out,
            self.row_starts,
            self.row_starts,
            self.row_ends,
            block_table_cols=0,
            page_size=1,
            topk=_TOPK,
            q_len_per_req=1,
            is_decode=False,
            compile_only=False,
        )


@pytest.mark.parametrize("missing", [None, "dsa_decode_topk", "dsa_prefill_topk"])
def test_tie_order_needs_a_decode_and_a_prefill_leaf(monkeypatch, missing):
    registry = KernelRegistry.get()
    find = registry.get_for_operator

    def without_missing(family, operator, **options):
        return [] if operator == missing else find(family, operator, **options)

    monkeypatch.setattr(registry, "get_for_operator", without_missing)
    expected = _TIE_ORDER if missing is None else frozenset()
    assert dsa_topk_tie_order_features() == expected


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("cols", (8192, 30720, 65536))
@pytest.mark.parametrize(
    ("reqs", "q_len_per_req"),
    # Decode rows of 1, 4, 16 and 64, and MTP verify rows four a request.
    ((1, 1), (4, 1), (16, 1), (64, 1), (1, 4), (4, 4), (16, 4)),
)
def test_decode_ties_select_one_result_in_every_plan(
    monkeypatch: pytest.MonkeyPatch,
    reqs: int,
    q_len_per_req: int,
    cols: int,
    shape: str,
) -> None:
    batch = _Decode(reqs, q_len_per_req, cols, shape, seed=reqs * 7 + cols)
    for plan in _plans(batch.rows, cols, is_decode=True):
        _force_plan(monkeypatch, plan)
        _assert_launches_select(
            batch.launch(batch.rows), batch.expected, batch.expected_lens, plan.kind
        )


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize(
    ("rows", "cols"),
    ((1, 8000), (2048, 8000), (64, 30000), (2048, 30000), (16, 65536), (2048, 65536)),
)
def test_prefill_ties_select_one_result_in_every_plan(
    monkeypatch: pytest.MonkeyPatch, rows: int, cols: int, shape: str
) -> None:
    chunk = _Prefill(rows, cols, shape, seed=rows + cols)
    expected, expected_lens = chunk.expected, chunk.expected_lens
    _assert_launches_select(
        chunk.compact_final, expected, expected_lens, "compact-final"
    )
    for plan in _plans(rows, cols, is_decode=False):
        _force_plan(monkeypatch, plan)
        _assert_launches_select(chunk.launch(rows), expected, expected_lens, plan.kind)


def _edge_rows(cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mixed rows of one chunk: empty, one key, below, at and above topk keys,
    and full rows; each with ties and signed zeros, and most with a start."""
    lens = [0, 1, _TOPK - 1, _TOPK, _TOPK + 1, 1025, 3 * 1024, cols - 777, cols]
    starts = [5, 1023, 1, 1024, 777, 1000, 511, 777, 0]
    rows = []
    for kind in ("equal", "zeros", "signs"):
        for start, length in zip(starts, lens):
            values = torch.zeros(length, device=_DEVICE)
            offsets = torch.arange(length, device=_DEVICE)
            if kind == "zeros":
                values[offsets % 3 != 0] = -0.0
            elif kind == "signs":
                values = ((offsets * 7) % 5 - 2).float()
            rows.append((start, values))
    logits = torch.full((len(rows), cols), float("inf"), device=_DEVICE)
    for row, (start, values) in enumerate(rows):
        logits[row, start : start + values.numel()] = values
    row_starts = torch.tensor([start for start, _ in rows], device=_DEVICE)
    row_lens = torch.tensor([values.numel() for _, values in rows], device=_DEVICE)
    return logits, row_starts, row_lens


@pytest.mark.parametrize("cols", (8000, 16448, 30000, 65536, 131072))
def test_prefill_edge_rows_follow_the_tie_rule(
    monkeypatch: pytest.MonkeyPatch, cols: int
) -> None:
    logits, starts, lens = _edge_rows(cols)
    row_starts, row_ends = starts.to(torch.int32), (starts + lens).to(torch.int32)
    expected = _reference_positions(logits, starts, lens)

    def launch(out: torch.Tensor, lens_out: torch.Tensor) -> None:
        flashinfer_topk._dsa_topk_indices(
            logits, row_starts, row_ends, topk=_TOPK, out=out, lens_out=lens_out
        )

    for plan in _plans(logits.shape[0], cols, is_decode=False):
        _force_plan(monkeypatch, plan)
        _assert_launches_select(
            launch, expected, lens.clamp(max=_TOPK).to(torch.int32), plan.kind
        )


@pytest.mark.parametrize("cols", (8000, 65536))
def test_prefill_without_the_tie_flag_picks_other_keys(cols: int) -> None:
    """The edge rows need the tie flag: the default selection takes other ties."""
    logits, starts, lens = _edge_rows(cols)
    expected = _reference_positions(logits, starts, lens)
    out = torch.full_like(expected, -7)
    row_starts, row_ends = starts.to(torch.int32), (starts + lens).to(torch.int32)
    sparse_mla._launch_dsa_topk_plan(
        logits,
        row_starts,
        row_ends,
        block_table=None,
        block_table_cols=None,
        page_size=1,
        topk=_TOPK,
        q_len_per_req=1,
        is_decode=False,
        emit_positions=True,
        flashinfer_ties=False,
        plan=sparse_mla._oneblock_launch_plan(cols, is_decode=False),
        out=out,
        lens_out=torch.empty_like(row_starts),
        compile_only=False,
    )
    assert not torch.equal(
        torch.sort(out, dim=1).values, torch.sort(expected, dim=1).values
    )


@pytest.mark.parametrize("shape", tuple(_CUTOFF_KEYS))
def test_cutoff_keys_follow_the_tie_rule(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """One place is left for the cutoff keys of a row: every plan takes the
    key that the rule picks, in MTP verify rows from token 0 and in prefill
    rows from nonzero starts."""
    cols = 30720
    above = set(range(_ABOVE_START, _ABOVE_START + _TOPK - 1))
    picked = torch.tensor(
        sorted(above | {_CUTOFF_PICK[shape]}), device=_DEVICE, dtype=torch.int32
    )
    batch = _Decode(1, 4, cols, shape, seed=cols)
    assert torch.equal(batch.positions, picked.expand(4, _TOPK))
    chunk = _Prefill(4, cols, shape, seed=cols)
    # From a start of 24 to 1023, offset 1000 is the higher column modulo
    # 1024, so a rule that counted from column 0 would pick it.
    assert ((chunk.row_starts >= 24) & (chunk.row_starts < 1024)).any()
    assert torch.equal(chunk.expected, picked.expand(4, _TOPK))
    for plan in _plans(batch.rows, cols, is_decode=True):
        _force_plan(monkeypatch, plan)
        _assert_launches_select(
            batch.launch(batch.rows), batch.expected, batch.expected_lens, plan.kind
        )
    for plan in _plans(chunk.row_starts.numel(), cols, is_decode=False):
        _force_plan(monkeypatch, plan)
        _assert_launches_select(
            chunk.launch(4), chunk.expected, chunk.expected_lens, plan.kind
        )


@pytest.mark.parametrize(
    ("reqs", "q_len_per_req"),
    # Each side of the wide multi-CTA tiles (8 rows), the sampled multi-CTA
    # kernel (12), the one-block cut-over (32) and the multi-CTA limit (72).
    ((7, 1), (8, 1), (11, 1), (3, 4), (32, 1), (33, 1), (18, 4), (73, 1)),
)
def test_decode_ties_at_plan_thresholds(
    monkeypatch: pytest.MonkeyPatch, reqs: int, q_len_per_req: int
) -> None:
    batch = _Decode(reqs, q_len_per_req, 30720, "integers", seed=reqs)
    for plan in _plans(batch.rows, 30720, is_decode=True):
        _force_plan(monkeypatch, plan)
        _assert_launches_select(
            batch.launch(batch.rows), batch.expected, batch.expected_lens, plan.kind
        )


@pytest.mark.parametrize("rows", (31, 32, 33))
def test_prefill_ties_at_plan_thresholds(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    # Each side of the tuned persistent prefill (32 rows, 128K columns) and
    # of the one-block cut-over (more than 32 rows).
    cols = 131072
    chunk = _Prefill(rows, cols, "integers", seed=rows)
    for plan in _plans(rows, cols, is_decode=False):
        _force_plan(monkeypatch, plan)
        _assert_launches_select(
            chunk.launch(rows), chunk.expected, chunk.expected_lens, plan.kind
        )


@pytest.mark.parametrize("cols", (30720, 65536))
def test_decode_rows_select_alike_in_every_batch_size_and_plan(
    monkeypatch: pytest.MonkeyPatch, cols: int
) -> None:
    """The first rows of a 64-row batch, alone and in batches of 4, 16 and
    64 rows, under every plan each batch may take, give the same bits."""
    batch = _Decode(64, 1, cols, "integers", seed=cols)
    runs = [
        (rows, plan) for rows in (1, 4, 16, 64) for plan in _plans(rows, cols, True)
    ]
    results = []
    for rows, plan in runs:
        _force_plan(monkeypatch, plan)
        out = torch.full((rows, _TOPK), -7, device=_DEVICE, dtype=torch.int32)
        lens_out = torch.empty((rows,), device=_DEVICE, dtype=torch.int32)
        batch.launch(rows)(out, lens_out)
        results.append((f"{rows} rows, {plan.kind}", out))
    first_label, first = results[0]
    for label, out in results[1:]:
        assert torch.equal(out[:1], first), f"{label} differs from {first_label}"
    for label, out in results:
        assert torch.equal(out, batch.expected[: out.shape[0]]), label


@pytest.mark.parametrize("cols", (8000, 65536))
def test_prefill_rows_select_alike_in_every_chunk_size_and_plan(
    monkeypatch: pytest.MonkeyPatch, cols: int
) -> None:
    """The first rows of a 2048-row chunk, alone and in chunks of 64 and 2048
    rows, under every plan each chunk may take, give the same bits."""
    chunk = _Prefill(2048, cols, "bucket", seed=cols)
    runs = [
        (rows, plan) for rows in (1, 64, 2048) for plan in _plans(rows, cols, False)
    ]
    results = []
    for rows, plan in runs:
        _force_plan(monkeypatch, plan)
        out = torch.full((rows, _TOPK), -7, device=_DEVICE, dtype=torch.int32)
        lens_out = torch.empty((rows,), device=_DEVICE, dtype=torch.int32)
        chunk.launch(rows)(out, lens_out)
        results.append((f"{rows} rows, {plan.kind}", out))
    first_label, first = results[0]
    for label, out in results[1:]:
        assert torch.equal(out[:1], first), f"{label} differs from {first_label}"
    for label, out in results:
        assert torch.equal(out, chunk.expected[: out.shape[0]]), label


@pytest.mark.parametrize(("q_len", "topk"), ((1, 2048), (4, 1024), (4, 2048)))
def test_dsa_decode_topk_warmup_compiles_each_plan(monkeypatch, q_len, topk) -> None:
    backend = flashinfer_topk
    device = torch.device("cpu", 0)
    max_requests, max_cols, page_size = 80 // q_len, 1048640, 64
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(sparse_mla, "_device_compute_units", lambda _: 256)
    monkeypatch.setattr(backend, "_warmed_decode_topk", set())
    compiled = set()
    compiled_select = set()
    sorted_widths = set()

    def record(kind, *args, grid, q_len_per_req, **kwargs):
        plan = backend._TopKLaunchPlan(
            kind,
            groups_per_row=kwargs.get("groups_per_row", 0),
            block_n=kwargs.get("LISTING_BLOCK_N", kwargs.get("BLOCK_N", 0)),
            load_elems=kwargs.get("LOAD_ELEMS", 0),
        )
        compiled.add((q_len_per_req, plan))

    def record_select(*args, grid, q_len_per_req, BLOCK_N, TILES_LOG2, **kwargs):
        compiled_select.add((q_len_per_req, BLOCK_N, TILES_LOG2))

    def record_sort(*args, grid, q_len_per_req, **kwargs):
        sorted_widths.add(q_len_per_req)

    for kind, kernel in (
        ("trivial", sparse_mla._dsa_trivial_topk_kernel),
        ("oneblock", sparse_mla._dsa_oneblock_manual_radix_topk_kernel),
        ("persistent-homogeneous", sparse_mla._dsa_persistent_radix_topk_kernel),
        ("multi-cta", sparse_mla._dsa_multi_cta_histogram_kernel),
        ("multi-cta-sampled", sparse_mla._dsa_sampled_multi_cta_topk_kernel),
    ):
        monkeypatch.setattr(kernel, "warmup", partial(record, kind))
    monkeypatch.setattr(
        sparse_mla._dsa_multi_cta_select_kernel, "warmup", record_select
    )
    monkeypatch.setattr(sparse_mla._dsa_sort_topk_kernel, "warmup", record_sort)
    # The dummy decode itself launches only the trivial plan.
    monkeypatch.setattr(
        sparse_mla._dsa_trivial_topk_kernel, "run", lambda *a, **kw: None
    )
    seq_lens = torch.tensor([q_len], dtype=torch.int32, device=device)
    backend._dsa_topk_indices(
        torch.empty((q_len, page_size), device=device),
        seq_lens,
        seq_lens,
        block_table=torch.zeros((1, 1), dtype=torch.int32, device=device),
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len,
        out=torch.empty((q_len, topk), dtype=torch.int32, device=device),
        lens_out=torch.empty(q_len, dtype=torch.int32, device=device),
        warm_bounds=(max_requests, max_cols),
    )
    expected = set()
    expected_select = set()
    for width in {1, q_len}:
        for cols in range(page_size, max_cols + 1, page_size):
            for requests in range(1, max_requests + 1):
                plan = backend._dsa_topk_plan(
                    requests * width, cols, topk, device, is_decode=True
                )
                expected.add((width, plan))
                if plan.kind == "multi-cta":
                    last_tile = (cols - 1) // plan.block_n
                    expected_select.add(
                        (width, plan.block_n, max(9, last_tile.bit_length()))
                    )
    assert sorted_widths == {1, q_len}
    assert compiled == expected
    assert compiled_select == expected_select


@pytest.mark.parametrize("q_len", (1, 4, 8), ids=("decode", "verify4", "verify8"))
def test_dsa_decode_topk_warmup_covers_runtime_keys(q_len: int) -> None:
    backend = flashinfer_topk
    topk, page_size, max_cols = 2048, 64, 1048640

    def warm() -> None:
        q = torch.zeros((q_len, 32, 128), dtype=torch.bfloat16, device="cuda")
        weights = torch.ones((q_len, 32), device="cuda")
        seq_lens = torch.full((1,), q_len, dtype=torch.int32, device="cuda")
        index_k_cache = torch.zeros((page_size, 132), dtype=torch.uint8, device="cuda")
        plan = make_dsa_decode_plan(
            q,
            weights,
            seq_lens,
            index_k_cache,
            page_size=page_size,
            topk=topk,
            batch_invariant=False,
            slot_order="selection",
            logits_dtype=torch.float32,
            q_len_per_req=q_len,
            index_k_format="fp8_scaled",
            required_features=_TIE_ORDER,
        )
        with kernel_warmup(enabled=True, decode_bounds=(80 // q_len, max_cols)):
            dsa_decode_topk(
                q,
                weights,
                seq_lens,
                torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
                plan=plan,
                softmax_scale=1.0,
                index_k_cache=index_k_cache,
            )

    def run(case: tuple[int, int, int, int, int]) -> None:
        q_len, rows, cols, req_offset, row_offset = case
        reqs = rows // q_len
        pages = cols // page_size
        seq_lens = torch.full(
            (reqs + req_offset,), cols, dtype=torch.int32, device="cuda"
        )[req_offset:]
        out = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
        lens_out = torch.empty((rows + row_offset,), dtype=torch.int32, device="cuda")[
            row_offset:
        ]
        backend._dsa_topk_indices(
            torch.randn((rows, cols), device="cuda"),
            seq_lens,
            seq_lens,
            block_table=torch.arange(pages, dtype=torch.int32, device="cuda").repeat(
                reqs, 1
            ),
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len,
            out=out,
            lens_out=lens_out,
        )
        causal_lens = (
            cols
            - q_len
            + 1
            + torch.arange(q_len, dtype=torch.int32, device="cuda").repeat(reqs)
        )
        torch.testing.assert_close(lens_out, causal_lens.clamp(max=topk))

    sweep = [
        (q_len, rows, 65600, 0, 0)
        for rows in (1, 4, 8, 9, 11, 12, 16, 48, 72)
        if rows % q_len == 0
    ]
    sweep += [
        (q_len, rows, 16448, req_offset, row_offset)
        for rows in (q_len, 8, 16)
        for req_offset, row_offset in ((0, 0), (1, 0), (0, 1), (1, 1))
    ]
    sweep += [
        (q_len, q_len, 1024, 0, 0),
        (q_len, q_len, 16384, 0, 0),
        (q_len, q_len, max_cols, 0, 0),
        (q_len, 80, 65600, 0, 0),
    ]
    if q_len == 4:
        # After a pure prefill the draft selects one row per request.
        sweep += [(1, rows, 65536, 0, 0) for rows in (8, 9, 11, 12, 16)]
    assert_warmup_covers(
        (
            sparse_mla._dsa_trivial_topk_kernel,
            sparse_mla._dsa_oneblock_manual_radix_topk_kernel,
            sparse_mla._dsa_multi_cta_histogram_kernel,
            sparse_mla._dsa_multi_cta_select_kernel,
            sparse_mla._dsa_sampled_multi_cta_topk_kernel,
            sparse_mla._dsa_sort_topk_kernel,
        ),
        warm=warm,
        run=run,
        sweep=sweep,
    )


def test_dsa_prefill_topk_warmup_covers_long_histories() -> None:
    """One narrow startup chunk prepares the selection kernels of long
    histories, and the scorer takes history slots at any int64 offset, without
    a compile while serving."""
    heads = 32
    cache = torch.zeros((1600, _PAGE * 132), device=_DEVICE, dtype=torch.uint8)
    slots = torch.arange(1600 * _PAGE + 1, device=_DEVICE) % (1600 * _PAGE)

    def run(
        shape: tuple[int, int, int],
        warm_variants: bool = False,
        max_logits_bytes: int | None = None,
    ) -> None:
        rows, keys, offset = shape
        flashinfer_topk.launch_gluon_dsa_prefill_topk_flashinfer_gfx950(
            torch.ones((rows, heads, 128), device=_DEVICE, dtype=torch.bfloat16),
            torch.ones((rows, heads), device=_DEVICE),
            slots[offset : offset + keys],
            torch.zeros((rows,), device=_DEVICE, dtype=torch.int32),
            torch.full((rows,), keys, device=_DEVICE, dtype=torch.int32),
            topk=_TOPK,
            softmax_scale=0.1,
            index_k_cache=cache,
            page_size=_PAGE,
            max_logits_bytes=max_logits_bytes,
            warm_variants=warm_variants,
            slot_order="selection",
        )

    def serve(shape: tuple[int, int, int]) -> None:
        run(shape)
        # Tiles of three rows slice the row bounds at unaligned rows.
        run(shape, max_logits_bytes=3 * shape[1] * 4)

    cus = torch.cuda.get_device_properties(0).multi_processor_count
    assert_warmup_covers(
        (
            standard_cache_logits.gluon_dsa_prefill_topk_fp8_rows_gfx950,
            sparse_mla._dsa_sampled_topk_kernel,
            sparse_mla._dsa_persistent_radix_topk_kernel,
            sparse_mla._dsa_oneblock_manual_radix_topk_kernel,
            sparse_mla._dsa_sort_topk_kernel,
        ),
        lambda: run((16, 4096, 0), warm_variants=True),
        serve,
        (
            (40, 98304, 1),
            (cus + 8, 4096, 0),
            (cus + 8, 65536, 0),
            (4, 102400, 0),
            (37, 60011, 1),
            (1, 1, 1),
            (5, 4097, 3),
        ),
    )


def _scaled_plane(pages: int, page_pad: int, generator: torch.Generator):
    """An fp8_scaled plane of random keys whose row scales are not powers of two."""
    slots = pages * _PAGE
    codes = torch.randn((slots, 128), device=_DEVICE, generator=generator) * 100
    scales = torch.rand((slots,), device=_DEVICE, generator=generator) + 0.01
    plane = torch.zeros(
        (pages, _PAGE * 132 + page_pad), device=_DEVICE, dtype=torch.uint8
    )
    plane[:, : _PAGE * 128] = (
        codes.to(torch.float8_e4m3fn).view(torch.uint8).reshape(pages, -1)
    )
    plane[:, _PAGE * 128 : _PAGE * 132] = scales.view(torch.uint8).reshape(pages, -1)
    return plane.reshape(slots, 132) if page_pad == 0 else plane[:, : _PAGE * 132]


def _past_2gib(
    plane: torch.Tensor, slots: torch.Tensor, page_stride_bytes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The page view ``plane`` with every page but page 0 past 2 GiB of a larger
    plane, and ``slots`` moved with their pages."""
    shift = 2**31 // page_stride_bytes + 1
    far = torch.zeros(
        (shift + plane.shape[0], page_stride_bytes), device=_DEVICE, dtype=torch.uint8
    )[:, : plane.shape[1]]
    far[0] = plane[0]
    far[shift:] = plane
    far_slots = torch.where(slots < _PAGE, slots, slots + shift * _PAGE)
    assert int(far_slots.max()) // _PAGE * page_stride_bytes > 2**31
    return far, far_slots


# (history, chunk) tokens of each request.
_PREFILL_REQUESTS = {
    "one_key": ((0, 1),),
    "short_rows": ((0, 40), (3, 5)),
    "chunk_edge": ((4095, 3), (4090, 9)),
    "two_histories": ((9000, 21), (70001, 30)),
    "sixteen": tuple((257 * i, 3 + i % 5) for i in range(16)),
    "long": ((409_600, 13),),
    "million": ((1_048_576, 9),),
    # More than 2 GiB of scores in one launch.
    "wide_chunk": ((1_048_000, 600),),
}


# (heads, query dtype, head weight dtype, page padding)
_PREFILL_FORMATS = (
    (32, torch.bfloat16, torch.float32, 0),
    (32, torch.bfloat16, torch.bfloat16, 512),
    (64, torch.bfloat16, torch.float32, 0),
    (32, torch.float8_e4m3fn, torch.float32, 0),
    (64, torch.float8_e4m3fn, torch.bfloat16, 512),
)


@pytest.mark.parametrize(
    ("requests", "heads", "q_dtype", "weight_dtype", "page_pad", "far_pages"),
    (
        *(
            (requests, *query_format, False)
            for requests in _PREFILL_REQUESTS
            if requests != "wide_chunk"
            for query_format in _PREFILL_FORMATS
        ),
        # One case for each buffer over 2 GiB: the wide chunk alone needs over 8 GiB.
        ("wide_chunk", 32, torch.bfloat16, torch.float32, 0, False),
        ("two_histories", 32, torch.bfloat16, torch.float32, 512, True),
    ),
)
def test_prefill_scores_and_picks_equal_the_one_row_scorer(
    requests: str,
    heads: int,
    q_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    page_pad: int,
    far_pages: bool,
) -> None:
    """With a power-of-two softmax scale, each row has the score bits of the
    ``standard`` prefill scorer and its FlashInfer-order top-k, for rows that
    start inside a key chunk, evicted pages that share page 0, and tied keys.
    ``far_pages`` moves the keys of the multi-row scorer past 2 GiB of plane."""
    generator = torch.Generator(device=_DEVICE).manual_seed(len(requests) + heads)
    plane = _scaled_plane(512, page_pad, generator)
    slots, starts, ends = [], [], []
    base = 0
    for history, chunk in _PREFILL_REQUESTS[requests]:
        tokens = history + chunk
        # 512 pages repeat over a long history, so equal keys tie at the cutoff.
        pages = torch.randint(
            0, 512, (tokens // _PAGE + 1,), device=_DEVICE, generator=generator
        )
        pages[1 : pages.numel() // 4] = 0
        slots.append(
            (pages[:, None] * _PAGE + torch.arange(_PAGE, device=_DEVICE)).flatten()[
                :tokens
            ]
        )
        starts += [base] * chunk
        ends += range(base + history + 1, base + tokens + 1)
        base += tokens
    # A row without a candidate.
    starts.append(base)
    ends.append(base)
    workspace = torch.cat(slots)
    row_starts = torch.tensor(starts, dtype=torch.int32, device=_DEVICE)
    row_ends = torch.tensor(ends, dtype=torch.int32, device=_DEVICE)
    rows = len(starts)
    q = torch.randn((rows, heads, 128), device=_DEVICE, generator=generator)
    q_scales = None
    if q_dtype == torch.float8_e4m3fn:
        q *= 50
        q_scales = torch.rand((rows, heads), device=_DEVICE, generator=generator) + 0.01
    q = q.to(q_dtype)
    weights = torch.randn((rows, heads), device=_DEVICE, generator=generator).to(
        weight_dtype
    )
    page_stride_bytes = _PAGE * 132 + page_pad
    expected = sparse_mla._standard_prefill_logits(
        q,
        q_scales,
        plane,
        weights,
        workspace,
        row_starts,
        row_ends,
        page_size=_PAGE,
        page_stride_bytes=page_stride_bytes,
        q_is_fp8=q_scales is not None,
        softmax_scale=2.0**-6,
    )
    if far_pages:
        plane, workspace = _past_2gib(plane, workspace, page_stride_bytes)
    scorer = standard_cache_logits.gluon_dsa_prefill_topk_fp8_rows_gfx950
    with recorded_kernel_launches(scorer) as (scorer_launches,):
        actual = sparse_mla._fp8_rows_prefill_logits(
            q,
            q_scales,
            plane,
            weights,
            workspace,
            row_starts,
            row_ends,
            index_k_format="fp8_scaled",
            page_size=_PAGE,
            page_stride_bytes=page_stride_bytes,
            softmax_scale=2.0**-6,
            logits_width=base,
            warm_relative=(),
        )
    assert len(scorer_launches) == 1
    (launched,) = scorer_launches
    assert launched_constexpr(scorer, launched, "Q_FORMAT") == (
        "bf16" if q_scales is None else "fp8_e4m3"
    )
    assert launched_constexpr(scorer, launched, "USE_BUFFER_LOAD") is not far_pages
    assert launched_constexpr(scorer, launched, "USE_BUFFER_STORE") is (
        requests != "wide_chunk"
    )
    for row, (start, end) in enumerate(zip(starts, ends)):
        assert torch.equal(
            actual[row, start:end].view(torch.int32),
            expected[row, start:end].view(torch.int32),
        ), f"row {row}"
    del actual

    # 64 rows at a time: the reference sorts every column.
    row_lens = row_ends - row_starts
    picks = torch.cat(
        [
            _reference_positions(*block)
            for block in zip(
                expected.split(64), row_starts.split(64), row_lens.split(64)
            )
        ]
    )
    del expected
    # One launch, and tiles of three rows. The wide chunk is for the one launch.
    tiles = (None,) if requests == "wide_chunk" else (None, 3 * base * 4)
    for max_logits_bytes in tiles:
        positions, lens = (
            flashinfer_topk.launch_gluon_dsa_prefill_topk_flashinfer_gfx950(
                q,
                weights,
                workspace,
                row_starts,
                row_ends,
                topk=_TOPK,
                softmax_scale=2.0**-6,
                index_k_cache=plane,
                page_size=_PAGE,
                q_scales=q_scales,
                max_logits_bytes=max_logits_bytes,
                slot_order="selection",
            )
        )
        assert torch.equal(lens, row_lens.clamp(max=_TOPK))
        assert torch.equal(positions, picks)


def _tied_index_inputs(rows: int, tokens: int) -> tuple[torch.Tensor, ...]:
    """Queries, head weights and an FP8 index-K plane of equal keys, so every
    token of a row has the same score."""
    q = torch.ones((rows, 32, 128), dtype=torch.bfloat16, device=_DEVICE)
    weights = torch.ones((rows, 32), device=_DEVICE)
    # Byte 0x3F is 1.875 as an E4M3 code, and four of them are a 0.747 scale.
    plane = torch.full((tokens, 132), 0x3F, dtype=torch.uint8, device=_DEVICE)
    return q, weights, plane


@pytest.mark.parametrize("slot_order", ("selection", "sorted"))
@pytest.mark.parametrize("q_len", (1, 4))
def test_decode_takes_the_tie_order_leaf_only_on_request(
    slot_order: str, q_len: int
) -> None:
    q, weights, plane = _tied_index_inputs(q_len, _PAGE)
    seq_lens = torch.full((1,), q_len, dtype=torch.int32, device=_DEVICE)

    def leaf(required_features: frozenset[str]) -> str:
        return make_dsa_decode_plan(
            q,
            weights,
            seq_lens,
            plane,
            page_size=_PAGE,
            topk=_TOPK,
            batch_invariant=False,
            slot_order=slot_order,
            logits_dtype=torch.float32,
            q_len_per_req=q_len,
            index_k_format="fp8_scaled",
            required_features=required_features,
        ).spec.name

    assert leaf(frozenset()) == "gluon_dsa_decode_topk_standard_gfx950"
    assert leaf(_TIE_ORDER) == "gluon_dsa_decode_topk_flashinfer_gfx950"


def test_tie_order_request_without_a_leaf_is_an_error() -> None:
    q, weights, _ = _tied_index_inputs(1, _PAGE)
    plane = torch.zeros((_PAGE, 128), dtype=torch.bfloat16, device=_DEVICE)
    seq_lens = torch.ones((1,), dtype=torch.int32, device=_DEVICE)
    with pytest.raises(NoKernelFoundError):
        make_dsa_decode_plan(
            q,
            weights,
            seq_lens,
            plane,
            page_size=_PAGE,
            topk=_TOPK,
            batch_invariant=False,
            slot_order="selection",
            logits_dtype=torch.float32,
            required_features=_TIE_ORDER,
        )


def test_prefill_takes_the_tie_order_leaf_only_on_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The tie-order leaf serves tied scores in its order only on request."""
    rows, tokens = 4, 128 * _PAGE
    q, weights, plane = _tied_index_inputs(rows, tokens)
    row_ends = torch.arange(
        tokens - rows + 1, tokens + 1, dtype=torch.int32, device=_DEVICE
    )
    capture = ShapeCapture()
    capture.enabled = True
    monkeypatch.setattr(ShapeCapture, "_instance", capture)

    def select(required_features: frozenset[str]) -> torch.Tensor:
        positions, lens = dsa_prefill_topk(
            q,
            weights,
            torch.arange(tokens, device=_DEVICE),
            torch.zeros_like(row_ends),
            row_ends,
            logits_dtype=torch.float32,
            topk=_TOPK,
            softmax_scale=1.0,
            batch_invariant=False,
            index_k_cache=plane,
            page_size=_PAGE,
            slot_order="selection",
            index_k_format="fp8_scaled",
            required_features=required_features,
        )
        assert (lens == _TOPK).all()
        return positions

    select(frozenset())
    positions = select(_TIE_ORDER)
    capture.dump(tmp_path / "shapes.json")
    records = json.loads((tmp_path / "shapes.json").read_text())
    assert [record["kernel_name"] for record in records] == [
        "gluon_dsa_prefill_topk_standard_gfx950",
        "gluon_dsa_prefill_topk_flashinfer_gfx950",
    ]
    tied = torch.zeros((rows, tokens), device=_DEVICE)
    assert torch.equal(positions.long(), dsa_tie_rule_topk(tied, row_ends, _TOPK))
