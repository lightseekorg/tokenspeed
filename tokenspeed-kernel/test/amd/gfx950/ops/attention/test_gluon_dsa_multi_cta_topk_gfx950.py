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

"""GFX950 multi-CTA decode top-k: sampled single-read selection.

A decode batch of 12 to a few dozen rows (MTP verify rows of long contexts)
splits each row over CTAs of one kernel. Every CTA lists, in one read of its
tiles, the keys at or below a bound sampled from the row, and the row's last
CTA selects the top-k from that list. A row whose bound lists too few or too
many keys takes radix passes over the whole row, and a row where more keys
share the threshold than places are left picks the tied keys in the order the
two-kernel split (which smaller batches take) lists them. These tests check
exact top-k sets on every path against ``torch.topk`` (MTP verify batches as
wide as a 1M max-model-len, shaped like real logits and adversarial to the
sample), the tied keys each row picks against a reference of that listing
order and against the two-kernel split itself, rows past 2**31 logits
elements, the bytes a launch reports, and that batches, lengths and widths
never recompile the kernel.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the gfx950 multi-CTA decode top-k",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # isort: skip
    sparse_mla,
)

_DEVICE = "cuda"
_TOPK = 2048
_PAGE = 64
# A --max-model-len 1048576 block table.
_WIDE_COLS = 16385 * _PAGE


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device=_DEVICE)
    generator.manual_seed(seed)
    return generator


def _distinct_row(length: int, shape: str, generator: torch.Generator) -> torch.Tensor:
    """``length`` distinct FP32 scores: ranks drawn by ``shape``, then mapped
    to values strictly increasing in rank, so every top-k set is unique."""
    positions = torch.arange(length, device=_DEVICE, dtype=torch.float32)
    noise = torch.randn(length, device=_DEVICE, generator=generator)
    if shape == "positional":
        # Attention-sink and recent keys score high, as GLM-5.3's indexer does.
        noise += 3.0 * torch.exp(-positions / 64) + 2.0 * torch.exp(
            (positions - length) / 2048
        )
    ranks = torch.empty(length, device=_DEVICE, dtype=torch.float32)
    ranks[torch.argsort(noise)] = torch.arange(length, device=_DEVICE).float()
    quantile = (ranks + 0.5) / length
    if shape in ("gaussian", "positional"):
        return torch.special.ndtri(quantile)
    if shape == "heavy":
        # Log-normal: the top keys spread over many binades.
        return torch.exp(3.0 * torch.special.ndtri(quantile))
    if shape == "narrow":
        # Every key in [10, 11), one top-12-bit bucket, which the top-k
        # crowds: spread over [10, 10.5) while the keys stay distinct there,
        # consecutive floats from 10 past 2^19 keys.
        if length < 1 << 19:
            return 10.0 + ranks / (2 * length)
        ten = torch.tensor(10.0, device=_DEVICE).view(torch.int32)
        return (ten + ranks.to(torch.int32)).view(torch.float32)
    raise ValueError(shape)


class _Batch:
    """A decode batch: requests of ``q_len_per_req`` causal rows in logits as
    wide as the block table, shuffled block tables, and +inf past each row so
    a selection must never reach it."""

    def __init__(
        self,
        seq_lens: list[int],
        q_len_per_req: int,
        cols: int,
        seed: int,
        logits: torch.Tensor | None = None,
    ) -> None:
        self.q_len_per_req = q_len_per_req
        self.rows = len(seq_lens) * q_len_per_req
        self.row_lens = [
            seq_len - (q_len_per_req - 1) + offset
            for seq_len in seq_lens
            for offset in range(q_len_per_req)
        ]
        generator = _generator(seed)
        max_pages = cols // _PAGE
        self.block_table = torch.stack(
            [
                torch.randperm(max_pages, device=_DEVICE, generator=generator)
                for _ in seq_lens
            ]
        ).to(torch.int32)
        self.logical_page = torch.argsort(self.block_table.long(), dim=1)
        self.seq_lens = torch.tensor(seq_lens, device=_DEVICE, dtype=torch.int32)
        if logits is None:
            logits = torch.empty((self.rows, cols), device=_DEVICE)
        self.logits = logits
        self.generator = generator

    def fill(self, shape: str) -> "_Batch":
        for row, row_len in enumerate(self.row_lens):
            self.logits[row, :row_len] = _distinct_row(row_len, shape, self.generator)
            self.logits[row, row_len:] = float("inf")
        return self

    def plan(self) -> sparse_mla._TopKLaunchPlan:
        return sparse_mla._dsa_topk_plan(
            self.rows,
            self.logits.shape[1],
            _TOPK,
            self.logits.device,
            is_decode=True,
        )

    def select(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's selected positions (sorted) and counts."""
        out = torch.full((self.rows, _TOPK), -7, device=_DEVICE, dtype=torch.int32)
        lens_out = torch.empty((self.rows,), device=_DEVICE, dtype=torch.int32)
        sparse_mla._dsa_topk_indices(
            self.logits,
            self.seq_lens,
            self.seq_lens,
            block_table=self.block_table,
            page_size=_PAGE,
            topk=_TOPK,
            q_len_per_req=self.q_len_per_req,
            out=out,
            lens_out=lens_out,
            emit_positions=False,
        )
        positions = []
        for row, row_len in enumerate(self.row_lens):
            count = min(row_len, _TOPK)
            assert int(lens_out[row]) == count
            assert (out[row, count:] == -1).all()
            slots = out[row, :count].long()
            req = row // self.q_len_per_req
            logical = self.logical_page[req, slots // _PAGE] * _PAGE + slots % _PAGE
            positions.append(torch.sort(logical).values)
        return positions, lens_out

    def assert_exact_sets(self) -> list[torch.Tensor]:
        positions, _ = self.select()
        for row, row_len in enumerate(self.row_lens):
            count = min(row_len, _TOPK)
            expected = torch.topk(self.logits[row, :row_len], count).indices
            assert torch.equal(
                positions[row], torch.sort(expected).values
            ), f"row {row} of {row_len} keys"
        return positions


# Real batches (MTP 3: four rows a request): long ragged contexts, a row of
# at most topk keys, rows that list every key (at most the list capacity, so
# one CTA past its LDS lists the rest directly), requests at the sample's
# register-capacity edges (131072 keys, and 262144 past which the stride stays
# and the sample streams), and rows of up to 1M keys whose samples stream.
_VERIFY_LENS = [
    104_000,
    279_999,
    131_072,
    1_500,
    8_192 + 3,
    6_001,
    243_001,
    65_536 * 4 + 17,
    186_000,
    50_004,
    2_051,
    219_000,
    600_001,
    268_000,
    118_000,
    1_048_000,
]


@pytest.mark.parametrize("shape", ("gaussian", "positional", "heavy", "narrow"))
def test_verify_batches_select_the_exact_top_k(shape: str) -> None:
    batch = _Batch(_VERIFY_LENS, 4, _WIDE_COLS, seed=len(shape)).fill(shape)
    assert batch.plan().kind == "multi-cta-sampled"
    batch.assert_exact_sets()


@pytest.mark.parametrize("compute_units", (250, 97))
def test_batches_sized_for_other_compute_unit_counts_select_exactly(
    monkeypatch: pytest.MonkeyPatch, compute_units: int
) -> None:
    """The batch's CTA budget follows the GPU's compute units; budgets that
    do not fill whole rounds of XCDs still run every CTA of every row."""
    monkeypatch.setattr(sparse_mla, "_device_compute_units", lambda _: compute_units)
    batch = _Batch(_VERIFY_LENS[:7], 4, _WIDE_COLS, seed=compute_units).fill("gaussian")
    assert batch.plan().kind == "multi-cta-sampled"
    for _ in range(2):
        batch.assert_exact_sets()


def _sample_positions(length: int) -> torch.Tensor:
    """The positions a row's sampled bound reads (``_multi_cta_sample_bound``)."""
    granule = sparse_mla._SAMPLED_MULTI_CTA_SAMPLE_GRANULE
    stride = sparse_mla._SAMPLED_MULTI_CTA_SAMPLE_STRIDE
    runs = sparse_mla._SAMPLED_MULTI_CTA_SAMPLE_KEYS // granule
    max_stride = sparse_mla._SAMPLED_MULTI_CTA_SAMPLE_MAX_STRIDE
    while -(-length // stride) > runs and stride < max_stride:
        stride *= 2
    starts = torch.arange(0, length, stride, device=_DEVICE)
    positions = (starts[:, None] + torch.arange(granule, device=_DEVICE)).flatten()
    return positions[positions < length]


@pytest.mark.parametrize("sample_holds", ("largest", "smallest"))
def test_rows_whose_sampled_bound_misses_select_exactly(sample_holds: str) -> None:
    """The sample holding the row's largest keys lists fewer than topk keys,
    its smallest more than the list holds: both take the radix passes over
    the row, including rows whose samples stream."""
    seq_lens = [200_003, 90_001, 140_000, 64_001, 700_001]
    batch = _Batch(seq_lens, 4, _WIDE_COLS, seed=7)
    for row, row_len in enumerate(batch.row_lens):
        values = torch.sort(
            _distinct_row(row_len, "gaussian", batch.generator),
            descending=sample_holds == "largest",
        ).values
        sampled = _sample_positions(row_len)
        rest = torch.ones(row_len, dtype=torch.bool, device=_DEVICE)
        rest[sampled] = False
        rest_positions = torch.nonzero(rest).squeeze(1)
        order = torch.cat(
            [
                sampled,
                rest_positions[
                    torch.randperm(
                        rest_positions.numel(),
                        device=_DEVICE,
                        generator=batch.generator,
                    )
                ],
            ]
        )
        batch.logits[row, order] = values
        batch.logits[row, row_len:] = float("inf")
    assert batch.plan().kind == "multi-cta-sampled"
    batch.assert_exact_sets()


def _order_keys(values: torch.Tensor) -> torch.Tensor:
    # _fp32_to_topk_key: smaller keys hold larger values.
    bits = values.view(torch.int32).long() & 0xFFFFFFFF
    return torch.where(bits >= 0x80000000, bits, bits ^ 0x7FFFFFFF)


def _two_kernel_listing_picks(
    row_values: torch.Tensor, tile_capacity: int, block_n: int
) -> torch.Tensor:
    """Reference of the two-kernel multi-CTA split's selection of a row: its
    keys above the threshold and, of the tied ones, the first in the order its
    last CTA visits the listed keys (overflow lists taken in tile order).
    Returns sorted positions."""
    granule, warps = 64, 8
    tile_group = 65536 // block_n
    chunk = 4096 // tile_group
    size = tile_group * chunk
    length = row_values.numel()
    keys = _order_keys(row_values)
    threshold = torch.sort(keys).values[_TOPK - 1]
    tiles = min(max(-(-length // block_n), tile_group), tile_capacity)
    num_tiles = min(-(-length // granule), tiles)
    groups = -(-num_tiles // tile_group)
    columns = torch.arange(length, device=_DEVICE)
    granules = columns // granule
    tile = granules % tiles
    local = (granules // tiles) * granule + columns % granule
    listed = torch.nonzero((keys >> 20) == (threshold >> 20)).squeeze(1)
    # Listed keys in tile, then column order; each one's rank in its tile.
    listed = listed[torch.argsort(tile[listed] * (1 << 32) + local[listed])]
    listed_tile = tile[listed]
    counts = torch.bincount(listed_tile, minlength=num_tiles)
    first = torch.cumsum(counts, 0) - counts
    ranks = torch.arange(listed.numel(), device=_DEVICE) - first[listed_tile]
    in_chunk_counts = torch.clamp(counts, max=chunk)
    chunk_start = torch.cumsum(in_chunk_counts, 0) - in_chunk_counts
    overflow_counts = counts - in_chunk_counts
    overflow_start = torch.cumsum(overflow_counts, 0) - overflow_counts
    in_chunk = ranks < chunk
    overflow = overflow_start[listed_tile] + ranks - chunk
    if (
        num_tiles > tile_group or int(overflow_counts.sum()) > 0
    ) and listed.numel() <= size:
        source = torch.zeros_like(ranks)
        position = torch.where(
            in_chunk,
            chunk_start[listed_tile] + ranks,
            int(in_chunk_counts.sum()) + overflow,
        )
    else:
        source = torch.where(
            in_chunk, listed_tile // tile_group, groups + overflow // size
        )
        position = torch.where(
            in_chunk, (listed_tile % tile_group) * chunk + ranks, overflow % size
        )
    span = warps * 256
    order = (
        source * size
        + (((position % span) // 4) * (size // span) + position // span) * 4
        + position % 4
    )
    above = torch.nonzero(keys < threshold).squeeze(1)
    tied = listed[keys[listed] == threshold]
    tied_order = order[keys[listed] == threshold]
    picked = tied[torch.argsort(tied_order)][: _TOPK - above.numel()]
    return torch.sort(torch.cat([above, picked])).values


@pytest.mark.parametrize(
    ("seq_lens", "q_len_per_req", "shape"),
    (
        # A few keys share the 2048th score (listed in LDS); one compacted list.
        ([150_003, 70_001, 120_000, 99_000], 4, "pairs"),
        # Every key in one top-12-bit bucket, 12-bit mantissas: hundreds tie,
        # tiles overflow their chunks and the two-kernel split streams its lists.
        ([90_000, 33_000, 70_000, 45_000], 4, "coarse"),
        # Integer scores: thousands tie (past the LDS list).
        ([60_000, 280_000, 20_000, 33_000], 4, "integers"),
        # At most 16 tiles a row and no overflow: one list of every chunk.
        ([40_000, 61_000, 52_000, 33_000], 4, "pairs"),
    ),
)
def test_excess_ties_pick_the_two_kernel_listing_order(
    seq_lens: list[int], q_len_per_req: int, shape: str
) -> None:
    batch = _Batch(seq_lens, q_len_per_req, 327680, seed=sum(seq_lens))
    for row, row_len in enumerate(batch.row_lens):
        if shape == "integers":
            values = torch.randint(
                0, 64, (row_len,), device=_DEVICE, generator=batch.generator
            ).float()
        else:
            if shape == "coarse":
                values = _distinct_row(row_len, "narrow", batch.generator)
                values = (values.view(torch.int32) & ~0x7FF).view(torch.float32)
            else:
                values = _distinct_row(row_len, "gaussian", batch.generator)
                # Three keys share the 2048th score, two of them past it.
                top = torch.topk(values, _TOPK + 2).indices
                values[top[_TOPK - 1 :]] = values[top[_TOPK - 1]].item()
        batch.logits[row, :row_len] = values
        batch.logits[row, row_len:] = float("inf")
    plan = batch.plan()
    assert plan.kind == "multi-cta-sampled"
    positions, _ = batch.select()
    tile_capacity = -(-batch.logits.shape[1] // plan.block_n)
    for row, row_len in enumerate(batch.row_lens):
        row_values = batch.logits[row, :row_len]
        kth = torch.topk(row_values, _TOPK).values[-1]
        assert int((row_values == kth).sum()) > int(
            (torch.topk(row_values, _TOPK).values == kth).sum()
        ), f"row {row} has no excess ties"
        expected = _two_kernel_listing_picks(row_values, tile_capacity, plan.block_n)
        assert torch.equal(positions[row], expected), f"row {row} of {row_len} keys"


def test_rows_past_2_31_logits_elements_select_exactly() -> None:
    """The last of 16 rows starts past 2**31 elements of the logits storage
    (row offsets in int64) and samples, lists and selects its own keys."""
    cols = 70_016
    rows = 16
    # A whole number of pages a row, so 4-key vector loads stay aligned.
    stride = -(-(2**31) // (rows - 1) // 64) * 64
    assert (rows - 1) * stride > 2**31
    storage = torch.empty((rows - 1) * stride + cols, device=_DEVICE)
    logits = torch.as_strided(storage, (rows, cols), (stride, 1))
    batch = _Batch([70_000, 69_001, 50_000, 64_005], 4, cols, seed=3, logits=logits)
    batch.fill("positional")
    assert batch.plan().kind == "multi-cta-sampled"
    batch.assert_exact_sets()
    del storage, logits, batch


def test_multi_cta_topk_reuses_its_kernel_across_batches() -> None:
    """Rows, row lengths, batch tiles and table widths are runtime values; the
    zero-once counters re-zero after every call."""
    kernel = sparse_mla._dsa_sampled_multi_cta_topk_kernel

    def run(seq_lens: list[int], cols: int, seed: int) -> None:
        batch = _Batch(seq_lens, 4, cols, seed=seed).fill("gaussian")
        assert batch.plan().kind == "multi-cta-sampled"
        for _ in range(2):
            batch.assert_exact_sets()

    run([100_000, 30_000, 70_000, 9_000], 131072, 1)
    with assert_no_triton_compile(kernel):
        run([131_000, 5_000, 2_000, 61_000], 131072, 2)
        run([40_000] * 12, 65536, 3)
        run([250_000, 9_000, 77_777, 120_000], 262144 + 64, 4)
        run([20_000] * 18, 65536, 5)


def test_multi_cta_topk_reports_the_bytes_it_moves() -> None:
    """Proton launch metadata: each row's logits read once, its list of up to
    LIST_CAP keys and slots written and read, and topk ids written."""
    rows, cols = 64, _WIDE_COLS
    metadata = sparse_mla._dsa_sampled_multi_cta_topk_kernel.launch_metadata(
        (448,),
        # A stand-in for the compiled kernel: metadata reads only its name.
        SimpleNamespace(name="topk"),
        {
            "logits": torch.empty((rows, cols), device="meta"),
            "rows": rows,
            "CAP": sparse_mla._SAMPLED_MULTI_CTA_LIST_CAP,
            "topk": _TOPK,
        },
    )
    assert metadata == {
        "name": "topk",
        "bytes": rows
        * (cols * 4 + sparse_mla._SAMPLED_MULTI_CTA_LIST_CAP * 16 + _TOPK * 4),
    }


@pytest.mark.parametrize("shape", ("pairs", "integers", "coarse"))
def test_rows_select_alike_on_both_sides_of_the_kernel_threshold(shape: str) -> None:
    """The same rows, tied keys included, select the same keys in a batch
    under the sampled kernel's row threshold (the two-kernel split) and in
    one at it (the sampled kernel)."""
    lens = [150_003, 70_001]
    small = _Batch(lens, 4, 327680, seed=5)
    large = _Batch(lens + [99_000], 4, 327680, seed=5)
    assert small.plan().kind == "multi-cta"
    assert large.plan().kind == "multi-cta-sampled"
    large.block_table[: len(lens)] = small.block_table
    large.logical_page[: len(lens)] = small.logical_page
    for row, row_len in enumerate(large.row_lens):
        if shape == "integers":
            # 200 scores: hundreds of copies each, and no tile lists more of
            # the threshold's bucket than its chunk holds.
            values = torch.randint(
                0, 200, (row_len,), device=_DEVICE, generator=large.generator
            ).float()
        elif shape == "coarse":
            values = _distinct_row(row_len, "narrow", large.generator)
            values = (values.view(torch.int32) & ~0x7FF).view(torch.float32)
        else:
            values = _distinct_row(row_len, "gaussian", large.generator)
            top = torch.topk(values, _TOPK + 2).indices
            values[top[_TOPK - 1 :]] = values[top[_TOPK - 1]].item()
        large.logits[row, :row_len] = values
        large.logits[row, row_len:] = float("inf")
    small.logits[:] = large.logits[: small.rows]
    small_positions, _ = small.select()
    large_positions, _ = large.select()
    for row in range(small.rows):
        if shape == "coarse":
            # Tiles overflow their chunks: the two-kernel split takes the
            # overflowing keys in atomic arrival order, so only the exact
            # top-k values are common.
            values = small.logits[row, : small.row_lens[row]]
            torch.testing.assert_close(
                torch.sort(values[small_positions[row]]).values,
                torch.sort(values[large_positions[row]]).values,
                rtol=0.0,
                atol=0.0,
            )
        else:
            assert torch.equal(small_positions[row], large_positions[row]), row
