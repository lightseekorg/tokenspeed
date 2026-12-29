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


"""MLA decode regression tests; GPU checks are grouped in TestGPU."""

import itertools
import math
import multiprocessing
import os
import subprocess
import sys
import textwrap
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from tokenspeed_mla.mla_helpers import compute_q_tile_layout


@dataclass(frozen=True)
class _Case:
    batch: int
    kv_len: int
    heads: int
    q_len: int
    page_size: int = 64

    def __post_init__(self):
        if min(self.batch, self.kv_len, self.heads, self.q_len) <= 0:
            raise ValueError("B, K, H and Q must be positive")
        if self.heads > 128 or self.q_len > self.kv_len:
            raise ValueError("Require H <= 128 and Q <= K")

    @property
    def name(self):
        return f"B{self.batch}_K{self.kv_len}_H{self.heads}_Q{self.q_len}"


def _make_inputs(case, dtype_name, variable_kv, device):
    """Return deterministic Q, paged KV, page tables and request-local KV lengths."""
    page_size = case.page_size

    generator = torch.Generator(device=device).manual_seed(42)
    dtype = {
        "fp8": torch.float8_e4m3fn,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[dtype_name]
    source_dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
    pages = math.ceil(case.kv_len / page_size)
    query = torch.randn(
        case.batch,
        case.q_len,
        case.heads,
        576,
        generator=generator,
        device=device,
        dtype=source_dtype,
    ).to(dtype)
    kv = torch.randn(
        case.batch * pages,
        page_size,
        576,
        generator=generator,
        device=device,
        dtype=source_dtype,
    ).to(dtype)
    # Unique shuffled physical pages avoid accidental cross-request sharing.
    # CuTe TMA page-table rows must have an even number of int32 indices at P64.
    table_width = math.ceil(pages / (128 // page_size)) * (128 // page_size)
    tables = torch.zeros(case.batch, table_width, device=device, dtype=torch.int32)
    tables[:, :pages] = torch.randperm(
        case.batch * pages, generator=generator, device=device, dtype=torch.int32
    ).reshape(case.batch, pages)
    lengths = [
        (
            max(case.q_len, case.kv_len - (b * 37) % max(1, case.kv_len // 2))
            if variable_kv
            else case.kv_len
        )
        for b in range(case.batch)
    ]
    seq_lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    return query, kv, tables, seq_lens


def _reference_mla(query, kv, tables, seq_lens, request_indices):
    """Return FP32 outputs for selected requests using dequantized inputs.

    Each query token sees K-Q+token+1 keys (bottom-right causal alignment).
    Gather one request at a time to bound long-context reference memory.
    """
    q_len, heads = query.shape[1:3]
    page_size = kv.shape[1]
    outputs = []
    for batch_idx in request_indices:
        length = int(seq_lens[batch_idx])
        page_ids = tables[batch_idx, : math.ceil(length / page_size)].long()
        # CPU advanced indexing does not implement FP8; gather its byte view.
        cache = kv.view(torch.uint8)[page_ids].view(kv.dtype)
        cache = cache.reshape(-1, 576)[:length].float()
        q = query[batch_idx].float().reshape(q_len * heads, 576)
        logits = (q @ cache.T).reshape(q_len, heads, length) * 192**-0.5
        visible = length - q_len + torch.arange(q_len, device=q.device) + 1
        mask = torch.arange(length, device=q.device)[None, :] < visible[:, None]
        logits.masked_fill_(~mask[:, None, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        outputs.append(probs @ cache[:, :512])
    return torch.stack(outputs)


def _check_output(actual, expected, dtype):
    """Check output dtype and values against FP32 reference."""
    output_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16
    if actual.dtype != output_dtype:
        raise AssertionError(f"Expected {output_dtype} output, got {actual.dtype}")
    actual = actual.float()
    # Match PR #4178's FP8 elementwise tolerance. Quantized softmax weights
    # can produce larger absolute errors on rows with cancellation; retain
    # the stricter global relative-RMSE guard below, including at long K.
    tolerance = 0.1 if dtype == "fp8" else 0.01
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    delta = actual - expected
    relative_rmse = (
        delta.square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-8)
    ).item()
    # An absolute tolerance alone could accept all-zero outputs at long K.
    if relative_rmse > (0.05 if dtype == "fp8" else 0.01):
        raise AssertionError(f"Relative RMSE too large: {relative_rmse:.6f}")


@pytest.mark.parametrize(
    "batch,q_len,heads,splits,expected",
    [
        (1, 1, 6, 32, 2),
        (1, 1, 48, 32, 2),
        (1, 1, 96, 32, 1),
        (1, 8, 96, 8, 1),
        (4, 1, 48, 32, 1),
        (1, 1, 6, 2, 2),
        (1, 1, 6, 1, 1),
    ],
)
def test_reducer_parallelism_uses_real_rows_and_available_splits(
    batch, q_len, heads, splits, expected
):
    decode = pytest.importorskip("tokenspeed_mla.mla_decode")
    assert decode._get_reducer_d_tiles(batch, q_len, heads, 148, splits) == expected


@pytest.mark.parametrize(
    "kv_len,tile_m,expected_splits",
    [
        (128, 128, 1),
        (384, 128, 3),
        (1024, 128, 8),
        (4096, 128, 32),
        (16512, 64, 43),
    ],
)
def test_fp8_workspace_counts_only_nonempty_partitions(kv_len, tile_m, expected_splits):
    decode = pytest.importorskip("tokenspeed_mla.mla_decode")
    splits, workspace = decode._get_split_kv_and_workspace_size(
        1, 1, 48, 512, 148, kv_len, torch.float8_e4m3fn, (tile_m, 128)
    )
    assert splits == expected_splits
    assert workspace == (0 if splits == 1 else 48 * splits * 513 * 4)
    k_tiles = (kv_len + 127) // 128
    tiles_per_split = (k_tiles + splits - 1) // splits
    assert (splits - 1) * tiles_per_split < k_tiles <= splits * tiles_per_split


@pytest.mark.parametrize(
    "kv_len,min_split_kv,expected_splits",
    [(6, 8, 1), (384, 8, 3), (1024, 8, 8)],
)
def test_fp8_min_split_does_not_create_empty_partitions(
    kv_len, min_split_kv, expected_splits
):
    decode = pytest.importorskip("tokenspeed_mla.mla_decode")
    splits, _ = decode._get_split_kv_and_workspace_size(
        32,
        6,
        96,
        512,
        152,
        kv_len,
        torch.float8_e4m3fn,
        (128, 128),
        min_split_kv,
    )
    assert splits == expected_splits


def test_bf16_split_selection_is_unchanged():
    decode = pytest.importorskip("tokenspeed_mla.mla_decode")
    splits, workspace = decode._get_split_kv_and_workspace_size(
        1, 1, 96, 512, 148, 128, torch.bfloat16, (128, 128)
    )
    assert splits == 32
    assert workspace == 96 * 32 * 513 * 4


@pytest.mark.parametrize(
    "heads,queries", [(16, 4), (64, 1), (96, 4), (96, 5), (128, 8)]
)
@pytest.mark.parametrize("max_batch,min_split", [(4, 1), (32, 8), (128, 1), (1025, 32)])
def test_split_task_capacity_covers_plans_and_slices(
    heads, queries, max_batch, min_split
):
    import tokenspeed_mla.mla_decode as decode

    capacity = decode.tokenspeed_mla_decode_task_capacity(
        max_batch, heads, queries, min_split, 148
    )
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        tiler, _, _, query_tiles, _ = decode._decode_query_layout(
            heads,
            queries,
            is_fp8=dtype == torch.float8_e4m3fn,
            compute_capability=(10, 0),
            packable=True,
        )
        for batch in range(1, max_batch + 1):
            splits = decode._get_split_kv(
                batch, query_tiles, 148, 1 << 20, dtype, tiler, min_split
            )
            width = decode._per_request_split_kv_width(1 << 20, tiler, min_split)
            assert min(batch * width, batch * splits + batch - 1) <= capacity


@pytest.mark.parametrize("dtype", ["fp8", "bf16"])
def test_input_pages_are_unique_and_tma_aligned(dtype):
    case = _Case(4, 129, 12, 8)
    q, kv, tables, lengths = _make_inputs(case, dtype, True, "cpu")
    q_again, kv_again, _, _ = _make_inputs(case, dtype, True, "cpu")
    assert torch.equal(q.view(torch.uint8), q_again.view(torch.uint8))
    assert torch.equal(kv.view(torch.uint8), kv_again.view(torch.uint8))
    assert tables.shape == (4, 4)  # Three used pages and one padded table index.
    assert torch.unique(tables[:, :3]).numel() == 12
    assert lengths.max() == 129
    assert lengths.min() >= case.q_len
    assert torch.unique(lengths).numel() > 1


def test_reference_uses_page_table_lengths_and_bottom_right_causality():
    # Zero logits make attention a simple prefix mean. Logical tokens are
    # [1, 3, 7] and [9, 11], with deliberately permuted physical pages.
    q = torch.zeros(2, 2, 1, 576)
    kv = torch.full((4, 2, 576), 1000.0)
    kv[2, 0].fill_(1)
    kv[2, 1].fill_(3)
    kv[0, 0].fill_(7)
    kv[3, 0].fill_(9)
    kv[3, 1].fill_(11)
    tables = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    output = _reference_mla(q, kv, tables, lengths, [0, 1])
    expected = torch.tensor([[2, 11 / 3], [9, 10]])[:, :, None, None].expand(
        2, 2, 1, 512
    )
    torch.testing.assert_close(output, expected)


def test_reference_dequantizes_fp8_before_arithmetic():
    q, kv, tables, lengths = _make_inputs(_Case(2, 67, 6, 4), "fp8", False, "cpu")
    output = _reference_mla(q, kv, tables, lengths, [0, 1])
    expected = _reference_mla(q.float(), kv.float(), tables, lengths, [0, 1])
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("dtype", ["fp8", "fp16", "bf16"])
def test_input_and_output_dtype_contract(dtype):
    q, kv, tables, lengths = _make_inputs(_Case(1, 67, 6, 4), dtype, False, "cpu")
    expected_dtype = {
        "fp8": torch.float8_e4m3fn,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[dtype]
    assert q.dtype == kv.dtype == expected_dtype
    expected = _reference_mla(q, kv, tables, lengths, [0])
    output_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16
    _check_output(expected.to(output_dtype), expected, dtype)
    wrong_dtype = torch.bfloat16 if dtype == "fp16" else torch.float16
    with pytest.raises(AssertionError, match="output"):
        _check_output(expected.to(wrong_dtype), expected, dtype)


@pytest.mark.parametrize("value", [0.0, float("nan")])
def test_accuracy_check_rejects_empty_graph_and_zero_long_context_outputs(value):
    expected = torch.full((1, 1, 1, 512), 0.001)
    actual = torch.full(expected.shape, value, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        _check_output(actual, expected, "fp8")


@pytest.mark.parametrize(
    "heads,queries,expected",
    [
        (96, 4, (384, 3, 128)),
        (96, 8, (768, 6, 128)),
        (96, 3, (288, 3, 32)),
        (48, 3, (144, 2, 16)),
        (12, 11, (132, 2, 4)),
        (128, 3, (384, 3, 128)),
    ],
)
def test_packed_tile_geometry(heads, queries, expected):
    assert compute_q_tile_layout(heads, queries, 128) == expected


@pytest.mark.parametrize("args", [(0, 4, 128), (96, 0, 128), (129, 4, 128), (96, 4, 0)])
def test_invalid_packed_geometry(args):
    with pytest.raises(ValueError):
        compute_q_tile_layout(*args)


@pytest.mark.parametrize("batch,expected_splits", [(1, 24), (4, 6)])
def test_packed_workspace_matches_launch_geometry(batch, expected_splits):
    import tokenspeed_mla.mla_decode as decode

    _, tiles, _ = compute_q_tile_layout(96, 4, 128)
    splits, workspace = decode._get_split_kv_and_workspace_size(
        batch, tiles, 128, 512, 148, 65536, torch.float8_e4m3fn, (128, 128)
    )
    assert splits == expected_splits
    assert workspace == batch * 128 * tiles * splits * 513 * 4


@pytest.mark.parametrize(
    "batch,queries,kv_len,pairs,capacity,expected",
    [
        (4, 4, 65536, 74, 6, 6),  # already fits six splits in one wave
        (16, 4, 65536, 74, 4, 3),  # 144 pairs in two waves
        (16, 8, 131072, 74, 4, 3),  # 288 pairs in four waves
        (18, 4, 65536, 74, 4, 4),
        (16, 4, 65536, 64, 4, 4),
        (16, 4, 65536, 74, 2, 1),  # two splits would add a full wave
        (16, 8, 65536, 74, 0, 1),
        (16, 4, 8192, 74, 4, 1),
        (24, 4, 65536, 74, 4, 1),
        (64, 8, 131072, 74, 4, 1),
    ],
)
def test_blackwell_uniform_splits(batch, queries, kv_len, pairs, capacity, expected):
    import tokenspeed_mla.mla_decode as decode

    _, tiles, _ = compute_q_tile_layout(96, queries, 128)
    floor = decode._blackwell_split_floor(
        batch * tiles, math.ceil(kv_len / 128), pairs, capacity
    )
    splits, size = decode._get_split_kv_and_workspace_size(
        batch,
        tiles,
        128,
        512,
        pairs * 2,
        kv_len,
        torch.float8_e4m3fn,
        (128, 128),
        floor,
    )
    assert splits == expected
    assert size == (batch * tiles * 128 * expected * 513 * 4 if expected > 1 else 0)


@pytest.mark.parametrize("capability", [(0, 0), (9, 0), (10, 1), (11, 0), (12, 0)])
@pytest.mark.parametrize("is_fp8", [False, True])
def test_decode_rejects_unsupported_architectures(capability, is_fp8):
    from tokenspeed_mla.mla_helpers import select_mla_decode_tilers

    with pytest.raises(ValueError, match="requires SM100, SM103 or SM107"):
        select_mla_decode_tilers(16, 4, is_fp8=is_fp8, compute_capability=capability)


@pytest.mark.parametrize("output_dtype", ["fp8", "bf16"])
@pytest.mark.parametrize(
    "heads,q_len,page_size,folded,packed",
    [
        (128, 2, 64, True, True),
        (128, 8, 128, True, True),
        (64, 4, 64, True, True),
        (128, 1, 64, False, True),  # one token half-fills the 256-row tile
        (128, 3, 64, False, True),
        (96, 4, 64, False, True),  # 384 rows: one full and one half tile
        (96, 8, 64, False, True),
        (128, 10, 64, False, False),  # more than 4 tiles
        (96, 11, 64, False, False),
        (128, 2, 1, False, False),
    ],
)
def test_sm107_output_shapes(heads, q_len, page_size, folded, packed, output_dtype):
    import cutlass
    from tokenspeed_mla.mla_decode_fp8_sm107 import (
        Sm107MultiHeadLatentAttentionForwardFP8 as Kernel,
    )

    fp8 = cutlass.Float8E4M3FN
    out_dtype = {"fp8": fp8, "bf16": cutlass.BFloat16}[output_dtype]
    for pack_q, expected in ((False, folded), (True, packed)):
        assert (
            Kernel.can_implement(
                heads, q_len, 512, 64, fp8, out_dtype, page_size, True, False, pack_q
            )
            is expected
        )


def test_sm107_workspace_uses_folded_rows_and_nonempty_splits():
    from tokenspeed_mla.mla_decode import _get_sm107_split_kv_and_workspace_size

    # K=129 has two 128-wide tiles, so a minimum of 4 splits keeps only 2.
    split_kv, size = _get_sm107_split_kv_and_workspace_size(1, 1, 256, 512, 148, 129, 4)
    assert split_kv == 2
    assert size == 256 * split_kv * 513 * 4


@pytest.mark.parametrize(
    "batch,q_tiles,expected_splits",
    [(1, 2, 23), (1, 3, 15), (4, 2, 5), (4, 3, 3), (16, 2, 1), (16, 3, 1), (64, 3, 1)],
)
@pytest.mark.parametrize("kv_len", [65536, 131072])
def test_sm107_split_selection_fills_one_wave_of_four_cta_clusters(
    batch, q_tiles, expected_splits, kv_len
):
    from tokenspeed_mla.mla_decode import _get_sm107_split_kv_and_workspace_size

    splits, size = _get_sm107_split_kv_and_workspace_size(
        batch, q_tiles, 256, 512, 196, kv_len, 1
    )
    assert splits == expected_splits
    assert size == (batch * q_tiles * 256 * splits * 513 * 4 if splits > 1 else 0)


@pytest.mark.parametrize(
    "batch,rows,kv_len,pairs,expected_tile",
    [
        (1, 48, 65536, 102, 128),
        (4, 128, 1024, 102, 128),
        (4, 129, 65536, 102, 256),
        (16, 384, 8192, 102, 256),
        (16, 384, 65536, 102, 128),
        (18, 384, 65536, 102, 256),  # Can't split, just over half a wave.
        (18, 384, 65536, 108, 128),  # Two splits fit on a larger GPU.
        (32, 320, 65536, 102, 128),
        (36, 384, 65536, 102, 256),  # Sparse second wave.
        (64, 384, 131072, 102, 128),
        (1, 768, 65536, 102, 128),
        (1, 768, 65536, 95, 256),  # Fewer than 16 splits per tile.
        (1, 768, 65537, 102, 256),
        (1, 640, 32768, 102, 128),
        (64, 768, 131072, 102, 256),
    ],
)
def test_sm107_packed_tile_selection(batch, rows, kv_len, pairs, expected_tile):
    from tokenspeed_mla.mla_decode import _select_sm107_m_tile

    tile = _select_sm107_m_tile(batch, rows, kv_len, torch.float8_e4m3fn, pairs)
    assert tile == expected_tile
    assert _select_sm107_m_tile(batch, rows, kv_len, torch.bfloat16, pairs) == 256


@pytest.mark.parametrize(
    "batch,tiles,kv_len,minimum,expected",
    [
        (1, 3, 65536, 1, 32),
        (1, 3, 131072, 1, 32),
        (1, 3, 131072, 34, 34),
        (4, 3, 65536, 1, 8),
        (16, 1, 65536, 1, 6),
        (16, 3, 65536, 4, 4),
        (64, 3, 131072, 1, 1),
    ],
)
def test_sm107_pair_workspace(batch, tiles, kv_len, minimum, expected):
    from tokenspeed_mla.mla_decode import _get_sm107_split_kv_and_workspace_size

    splits, size = _get_sm107_split_kv_and_workspace_size(
        batch, tiles, 128, 512, 204, kv_len, minimum
    )
    assert splits == expected
    assert size == (batch * tiles * 128 * splits * 513 * 4 if splits > 1 else 0)


@pytest.mark.parametrize(
    "batch,heads,kv_len,minimum,tail_splits,staged_tiles",
    [
        (16, 96, 65536, 1, 3, 3),
        (16, 80, 65537, 2, 3, 3),
        (30, 96, 65536, 1, 2, 1),
        (64, 96, 131072, 1, 2, 1),
        (4, 96, 131072, 1, 10, 3),
    ],
)
def test_sm107_pair_tail_workspace(
    monkeypatch, batch, heads, kv_len, minimum, tail_splits, staged_tiles
):
    import tokenspeed_mla.mla_decode as decode

    monkeypatch.setattr(decode, "get_max_active_clusters", {2: 102, 4: 42}.__getitem__)
    plan = decode._plan_sm107_decode(
        batch, heads * 4, 512, kv_len, minimum, torch.float8_e4m3fn
    )
    assert plan.pair_tail and not plan.partial_fp16
    assert (plan.m_tile, plan.split_kv) == (256, tail_splits)
    assert plan.workspace_size == batch * staged_tiles * 128 * tail_splits * 513 * 4
    assert plan.workspace_size <= decode.tokenspeed_mla_decode_workspace_size(
        batch, heads, 4, 512, minimum, 204
    )


def test_sm107_pair_tail_capacity_and_split_floor(monkeypatch):
    import tokenspeed_mla.mla_decode as decode

    monkeypatch.setattr(decode, "get_max_active_clusters", {2: 102, 4: 42}.__getitem__)
    for batch, kv_len, minimum in ((16, 65535, 1), (16, 65536, 3), (64, 65536, 2)):
        plan = decode._plan_sm107_decode(
            batch, 384, 512, kv_len, minimum, torch.float8_e4m3fn
        )
        assert not plan.pair_tail
        assert plan.split_kv >= minimum

    # No spare pairs remain to drain the last short chunks.
    monkeypatch.setattr(decode, "get_max_active_clusters", {2: 96, 4: 40}.__getitem__)
    plan = decode._plan_sm107_decode(16, 384, 512, 65536, 1, torch.float8_e4m3fn)
    assert not plan.pair_tail and plan.split_kv == 2


@pytest.mark.parametrize(
    "batch,kv_len,minimum,expected,partial_batches",
    [
        (1, 131072, 1, 15, 1),
        (4, 65536, 1, 5, 4),
        (4, 131072, 1, 5, 4),
        (15, 65536, 1, 2, 1),
        (16, 65536, 1, 2, 2),
        (16, 131072, 1, 2, 2),
        (16, 65536, 2, 2, 16),
        (16, 131072, 5, 5, 16),
        (64, 131072, 1, 1, 0),
    ],
)
def test_sm107_mixed_grid_split_workspace(
    monkeypatch, batch, kv_len, minimum, expected, partial_batches
):
    import tokenspeed_mla.mla_decode as decode

    # 42 full clusters cover 14 requests. Only the tail needs partials.
    monkeypatch.setattr(decode, "get_max_active_clusters", {2: 102, 4: 42}.__getitem__)
    plan = decode._plan_sm107_decode(
        batch, 768, 512, kv_len, minimum, torch.float8_e4m3fn
    )
    assert (plan.m_tile, plan.split_kv) == (256, expected)
    assert plan.workspace_size == partial_batches * 768 * expected * 513 * 4
    assert plan.workspace_size <= decode.tokenspeed_mla_decode_workspace_size(
        batch, 96, 8, 512, minimum, 204
    )


@pytest.mark.parametrize("rows,splits", [(384, 32), (768, 16)])
def test_sm107_pair_partial_storage(monkeypatch, rows, splits):
    import tokenspeed_mla.mla_decode as decode

    monkeypatch.setattr(decode, "get_max_active_clusters", {2: 102, 4: 42}.__getitem__)
    plan = decode._plan_sm107_decode(1, rows, 512, 65536, 1, torch.float8_e4m3fn)
    assert (plan.m_tile, plan.split_kv) == (128, splits)
    # The ordinary path must allocate FP32 partials even at high split counts.
    opt_in = os.environ.get("TOKENSPEED_MLA_FP16_PARTIALS") == "1"
    assert plan.partial_fp16 == opt_in
    assert plan.workspace_size == rows * splits * (512 * (2 if opt_in else 4) + 4)
    small = decode._plan_sm107_decode(4, 384, 512, 65536, 1, torch.float8_e4m3fn)
    assert small.workspace_size == 4 * 384 * 8 * 513 * 4


def test_sm107_split_minimum_is_preserved():
    from tokenspeed_mla.mla_decode import _get_sm107_split_kv_and_workspace_size

    splits, size = _get_sm107_split_kv_and_workspace_size(
        16, 3, 256, 512, 196, 65536, 8
    )
    assert splits == 8
    assert size == 16 * 3 * 256 * 8 * 513 * 4


def test_fp8_output_requires_sm107():
    from tokenspeed_mla.mla_decode import _sm107_fp8_out_decode

    q = torch.zeros(1, 2, 128, 576, dtype=torch.float8_e4m3fn)
    kv = torch.zeros(1, 64, 576, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="only supported on SM107"):
        _sm107_fp8_out_decode(
            q_latent=q[..., :512],
            q_rope=q[..., 512:],
            c_latent=kv[..., :512],
            c_rope=kv[..., 512:],
            block_tables=torch.zeros(1, 2, dtype=torch.int32),
            seq_lens=torch.full((1,), 64, dtype=torch.int32),
            workspace_buffer=torch.zeros(0, dtype=torch.int8),
            out=torch.zeros(1, 2, 128, 512, dtype=torch.float8_e4m3fn),
            page_size=64,
            max_seq_len=64,
            softmax_scale=1.0,
            output_scale=1.0,
            is_var_seq=True,
            causal_mask=True,
            window_left=-1,
            enable_pdl=False,
            return_lse=False,
            causal_seqs=None,
            cp_world=1,
            cp_rank=0,
            local_visible_lens=None,
            min_split_kv=1,
            compute_capability=(10, 0),
        )


class TestCompile:
    @pytest.mark.parametrize("per_request", [False, True])
    @pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
    @pytest.mark.parametrize(
        "dtype,heads,local_visible",
        [
            ("float8_e4m3fn", 16, False),
            ("float8_e4m3fn", 96, False),
            ("float8_e4m3fn", 16, True),
            ("float8_e4m3fn", 96, True),
            ("bfloat16", 16, False),
            ("bfloat16", 16, True),
        ],
    )
    def test_decode_architectures_and_causal_masks(
        self, capability, dtype, heads, local_visible, per_request
    ):
        # No device or host occupancy query is needed to compile another target.
        script = textwrap.dedent(f"""
            import torch
            import tokenspeed_mla.mla_decode as decode

            decode.get_max_active_clusters = lambda cluster_size: 1
            for causal_mask in (False, True):
                compiled = decode._get_compiled_mla_kernel(
                    torch_dtype=torch.{dtype},
                    page_size=64,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    is_persistent=False,
                    is_var_seq=True,
                    is_var_split_kv={per_request!r},
                    compute_capability={capability!r},
                    has_local_visible_lens={local_visible!r},
                    partial_fp16=False,
                    fold_sq_factor={4 if heads == 16 else 1},
                    causal_mask=causal_mask,
                    num_heads={heads},
                    seq_len_q=4,
                    return_lse=True,
                )
                assert compiled is not None
            """)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["CUTE_DSL_ARCH"] = f"sm_{capability[0]}{capability[1]}a"
        env["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"
        env["CUTE_DSL_NO_CACHE"] = "1"
        source = Path(__file__).resolve().parents[1] / "python"
        env["PYTHONPATH"] = os.pathsep.join(
            path for path in (str(source), env.get("PYTHONPATH", "")) if path
        )
        result = subprocess.run(
            [sys.executable, "-W", "error", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert result.returncode == 0, (
            f"Decode compilation failed for {capability} / {dtype}:\n"
            f"{result.stdout}\n{result.stderr}"
        )
        assert "Warning:" not in result.stderr, result.stderr

    @pytest.mark.parametrize("fp16_softmax", [True, False])
    @pytest.mark.parametrize("output_dtype", ["float8_e4m3fn", "bfloat16"])
    def test_sm107_output_causal_masks(self, fp16_softmax, output_dtype):
        script = textwrap.dedent(f"""
            import warnings
            import torch
            import tokenspeed_mla.mla_decode as decode

            warnings.simplefilter("error")
            decode.get_max_active_clusters = lambda cluster_size: 1
            for causal_mask in (False, True):
                compiled = decode._get_compiled_sm107_mla_kernel(
                    page_size=64,
                    num_heads=128,
                    seq_len_q=4,
                    is_var_seq=True,
                    causal_mask=causal_mask,
                    is_workspace_size_zero=False,
                    use_pdl=True,
                    use_fp16_softmax={fp16_softmax},
                    reducer_max_splits=32,
                    output_dtype=torch.{output_dtype},
                    m_tile=256,
                    partial_fp16=False,
                    pair_tail=False,
                )
                assert compiled is not None
            """)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["CUTE_DSL_ARCH"] = "sm_107a"
        env["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"
        env["CUTE_DSL_NO_CACHE"] = "1"
        source = Path(__file__).resolve().parents[1] / "python"
        env["PYTHONPATH"] = os.pathsep.join(
            path for path in (str(source), env.get("PYTHONPATH", "")) if path
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert (
            result.returncode == 0
        ), f"SM107 decode compilation failed:\n{result.stdout}\n{result.stderr}"
        assert "Warning:" not in result.stderr, result.stderr


def _check_decode_gpu(case, variable_kv, dtype, partial_fp16, min_split_kv):
    import tokenspeed_mla.mla_decode as decode
    from tokenspeed_mla import tokenspeed_mla_decode

    decode._FP16_PARTIALS = partial_fp16

    q, kv, tables, lengths = _make_inputs(case, dtype, variable_kv, "cuda")
    if dtype == "fp8":
        # Exercise the last tile without padding the page table to 128 keys.
        tables = tables[:, : math.ceil(case.kv_len / case.page_size)].contiguous()
    workspace_bytes = max(
        256 * 1024**2,
        case.batch
        * math.ceil(case.q_len * case.heads / 128)
        * 128
        * min_split_kv
        * 513
        * 4,
    )
    workspace = torch.zeros(workspace_bytes, dtype=torch.int8, device="cuda")
    out = torch.empty(
        case.batch,
        case.q_len,
        case.heads,
        512,
        dtype=torch.bfloat16 if dtype == "fp8" else q.dtype,
        device="cuda",
    )
    indices = (
        list(range(case.batch))
        if case.batch <= 4
        else sorted({0, case.batch // 2, case.batch - 1})
    )
    expected = _reference_mla(q, kv, tables, lengths, indices)
    kwargs = dict(
        query=q,
        kv_cache=kv,
        workspace_buffer=workspace,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=tables,
        seq_lens=lengths,
        max_seq_len=case.kv_len,
        softmax_scale=192**-0.5,
        output_scale=1.0,
        out=out,
        is_var_seq=variable_kv,
        causal_mask=True,
        window_left=-1,
        enable_pdl=False,
        return_lse=False,
        causal_seqs=None,
        cp_world=1,
        cp_rank=0,
        min_split_kv=min_split_kv,
    )
    tokenspeed_mla_decode(**kwargs)
    torch.cuda.synchronize()
    _check_output(out[indices], expected, dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        tokenspeed_mla_decode(**kwargs)
    out.fill_(float("nan"))
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    _check_output(out[indices], expected, dtype)


def _check_fp8_split_parity_gpu():
    import tokenspeed_mla as mla

    case = _Case(8, 81920, 32, 4)
    query, kv, tables, lengths = _make_inputs(case, "fp8", False, "cuda")
    # An explicit split floor keeps the partitions identical across schedules.
    args = dict(
        query=query,
        kv_cache=kv,
        workspace_buffer=torch.empty(256 << 20, dtype=torch.int8, device="cuda"),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=tables,
        seq_lens=lengths,
        max_seq_len=case.kv_len,
        softmax_scale=192**-0.5,
        causal_mask=True,
        min_split_kv=9,
        return_lse=True,
    )
    splits = torch.empty_like(lengths)
    offsets = torch.empty(case.batch + 1, device="cuda", dtype=torch.int32)
    capacity = mla.tokenspeed_mla_decode_task_capacity(
        case.batch,
        case.heads,
        case.q_len,
        args["min_split_kv"],
        mla.get_num_sm(query.device),
    )
    tasks = torch.empty(capacity, device="cuda", dtype=torch.int64)
    mla.tokenspeed_mla_decode_split_kvs(
        lengths,
        splits,
        offsets,
        tasks,
        num_heads=case.heads,
        q_len=case.q_len,
        max_seq_len=case.kv_len,
        min_split_kv=args["min_split_kv"],
        dtype=query.dtype,
    )
    compact = dict(
        block_split_kvs=splits, block_split_offsets=offsets, block_split_tasks=tasks
    )
    fixed, fixed_lse = mla.tokenspeed_mla_decode(is_var_seq=False, **args)
    for plan in ({}, compact):
        out, lse = mla.tokenspeed_mla_decode(is_var_seq=True, **args, **plan)
        assert torch.equal(fixed.view(torch.uint8), out.view(torch.uint8))
        assert torch.equal(fixed_lse.view(torch.uint8), lse.view(torch.uint8))


def _check_wide_page_table_gpu():
    import tokenspeed_mla.mla_decode as decode

    case = _Case(33, 1159, 96, 4)
    q, kv, tables, lengths = _make_inputs(case, "fp8", False, "cuda")
    # Only the first few pages of each row are live. The last row starts
    # beyond 2**31 int32 indices even though the stride itself fits in int32.
    width = (1 << 31) // (case.batch - 1) + 1
    wide = torch.empty((case.batch, width), device="cuda", dtype=torch.int32)
    wide[:, : tables.shape[1]].copy_(tables)
    kwargs = dict(
        query=q,
        kv_cache=kv,
        workspace_buffer=torch.empty(0, dtype=torch.int8, device="cuda"),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        seq_lens=lengths,
        max_seq_len=case.kv_len,
        softmax_scale=192**-0.5,
        is_var_seq=False,
        return_lse=True,
    )
    expected = decode.tokenspeed_mla_decode(block_tables=tables, **kwargs)
    misses = decode._get_compiled_mla_kernel.cache_info().misses
    actual = decode.tokenspeed_mla_decode(block_tables=wide, **kwargs)
    assert decode._get_compiled_mla_kernel.cache_info().misses == misses
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _check_packed_gpu():
    import tokenspeed_mla.mla_decode as decode

    torch.backends.cuda.matmul.allow_tf32 = False
    workspace = torch.zeros(32 * 1024**2, dtype=torch.int8, device="cuda")
    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    original_compile = decode._get_compiled_mla_kernel
    selections = []

    def record_compile(*args, **kwargs):
        selections.append(kwargs["pack_q"])
        return original_compile(*args, **kwargs)

    decode._get_compiled_mla_kernel = record_compile
    cases = [
        # Cross-query masks straddle a K128 boundary, with split-KV.
        (_Case(1, 129, 96, 4), "fp8", False, False, False, True),
        (_Case(4, 257, 96, 8), "fp8", True, True, False, True),
        (_Case(8, 32768, 96, 4), "fp8", True, True, False, True),
        (_Case(16, 32768, 96, 4), "fp8", True, True, False, True),
        (_Case(24, 32768, 96, 4), "fp8", True, True, False, True),
        # Partial final rows, no reducer, and multiple persistent work items.
        (_Case(32, 128, 96, 5), "fp8", False, False, False, True),
        (_Case(1, 257, 48, 3), "fp8", False, True, False, True),
        # FP16/BF16 share packing, including tails, folding and PDL.
        (_Case(1, 129, 96, 4), "bf16", False, False, False, True),
        (_Case(1, 129, 96, 4), "fp16", False, False, False, True),
        (_Case(4, 257, 96, 8), "fp16", True, True, False, True),
        (_Case(32, 128, 96, 5), "fp16", False, False, False, True),
        # Equal tile counts retain folding, including small-head decode.
        (_Case(32, 128, 96, 3), "fp8", False, False, False, False),
        (_Case(1, 129, 48, 4), "fp16", False, False, False, False),
        (_Case(4, 4096, 8, 1), "fp8", True, True, False, False),
        (_Case(4, 4096, 8, 4), "fp8", True, True, False, False),
        (_Case(4, 4096, 16, 4), "fp8", True, True, False, False),
        (_Case(4, 4096, 64, 4), "fp8", True, True, False, False),
        # Existing M64 and token-gapped M128 paths stay selected.
        (_Case(1, 129, 12, 4), "fp8", False, False, False, False),
        (_Case(1, 129, 96, 4), "fp8", False, False, True, False),
        (_Case(1, 129, 96, 4), "fp16", False, False, True, False),
    ]
    for case, dtype, variable_kv, pdl, token_gap, expected_packed in cases:
        q, kv, tables, lengths = _make_inputs(case, dtype, variable_kv, "cuda")
        if token_gap:
            storage = torch.empty(
                (case.batch, case.q_len * 2, case.heads, 576),
                device="cuda",
                dtype=q.dtype,
            )
            view = storage[:, ::2]
            view.copy_(q)
            q = view
        indices = list(range(case.batch))
        expected = _reference_mla(q, kv, tables, lengths, indices)
        # Guard the final output allocation against tail-row writes.
        storage = torch.full(
            (case.batch * case.q_len * case.heads * 512 + 1024,),
            123.0,
            dtype=torch.float16 if dtype == "fp16" else torch.bfloat16,
            device="cuda",
        )
        out = storage[512:-512].view(case.batch, case.q_len, case.heads, 512)
        kwargs = dict(
            query=q,
            kv_cache=kv,
            # Exercise the runtime's workspace bound even for small H * Q.
            workspace_buffer=workspace[: num_sms * case.heads * case.q_len * 513 * 4],
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=tables,
            seq_lens=lengths,
            max_seq_len=case.kv_len,
            softmax_scale=192**-0.5,
            is_var_seq=variable_kv,
            enable_pdl=pdl,
            out=out,
            return_lse=True,
        )
        result, lse = decode.tokenspeed_mla_decode(**kwargs)
        assert selections[-1] is expected_packed
        torch.cuda.synchronize()
        _check_output(result, expected, dtype)
        # Uniform attention exposes off-by-one causal boundaries in LSE.
        q.zero_()
        expected = _reference_mla(q, kv, tables, lengths, indices)
        visible = (
            lengths[:, None]
            - case.q_len
            + torch.arange(1, case.q_len + 1, device="cuda")[None, :]
        )
        expected_lse = visible.float().log2()[:, :, None].expand(-1, -1, case.heads)
        result, lse = decode.tokenspeed_mla_decode(**kwargs)
        torch.cuda.synchronize()
        torch.testing.assert_close(lse, expected_lse, atol=2e-5, rtol=1e-5)
        _check_output(result, expected, dtype)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result, lse = decode.tokenspeed_mla_decode(**kwargs)
        result.fill_(float("nan"))
        lse.fill_(float("nan"))
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        _check_output(result, expected, dtype)
        torch.testing.assert_close(lse, expected_lse, atol=2e-5, rtol=1e-5)
        assert torch.all(storage[:512] == 123) and torch.all(storage[-512:] == 123)
        print(
            f"Packed Q verified: {case.name} dtype={dtype} packed={expected_packed}",
            flush=True,
        )


def _check_packed_masks_gpu(interleave):
    from tokenspeed_mla import tokenspeed_mla_decode

    torch.backends.cuda.matmul.allow_tf32 = False
    workspace = torch.zeros(256 * 1024**2, dtype=torch.int8, device="cuda")
    # Narrow and multi-tile windows exercise the unsplit epilogue and reducer.
    # H96/Q5 also puts both the window boundary and output in a partial tile.
    case = _Case(2, 769, 96, 5)
    for dtype in ("fp8", "fp16", "bf16"):
        q, kv, tables, lengths = _make_inputs(case, dtype, True, "cuda")
        for window in (4, 256):
            for causal in (False, True):
                expected = torch.empty(
                    case.batch, case.q_len, case.heads, 512, device="cuda"
                )
                expected_lse = torch.empty(
                    case.batch, case.q_len, case.heads, device="cuda"
                )
                visible = torch.empty_like(expected_lse)
                for batch in range(case.batch):
                    length = int(lengths[batch])
                    keys = kv.float()[tables[batch].long()].reshape(-1, 576)
                    for row in range(case.q_len):
                        low = max(0, length - case.q_len - window + row)
                        high = length - case.q_len + row + 1 if causal else length
                        logits = q[batch, row].float() @ keys[low:high].T
                        logits *= 192**-0.5
                        expected[batch, row] = logits.softmax(-1) @ keys[low:high, :512]
                        expected_lse[batch, row] = logits.logsumexp(-1) / torch.log(
                            torch.tensor(2.0, device="cuda")
                        )
                        visible[batch, row] = high - low
                kwargs = dict(
                    query=q,
                    kv_cache=kv,
                    workspace_buffer=workspace,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    block_tables=tables,
                    seq_lens=lengths,
                    max_seq_len=case.kv_len,
                    softmax_scale=192**-0.5,
                    is_var_seq=True,
                    causal_mask=causal,
                    window_left=window,
                    enable_pdl=True,
                    return_lse=True,
                )
                result, lse = tokenspeed_mla_decode(**kwargs)
                _check_output(result, expected, dtype)
                lse_tol = 0.05 if dtype == "fp8" else 0.002
                torch.testing.assert_close(lse, expected_lse, atol=lse_tol, rtol=0.001)
                # A uniform query makes each window's exact key count observable.
                zero_kwargs = dict(kwargs, query=torch.zeros_like(q))
                _, lse = tokenspeed_mla_decode(**zero_kwargs)
                torch.testing.assert_close(lse, visible.log2(), atol=2e-5, rtol=1e-5)
                print(
                    f"Window verified: dtype={dtype} window={window} causal={causal}",
                    flush=True,
                )

    # DCP keys use global positions for the causal upper boundary. Check the
    # token-strided and block-interleaved layouts against an explicit reference.
    torch.manual_seed(31)
    world, q_len, heads = 2, 5, 96
    query = torch.randn(1, q_len, heads, 576, device="cuda", dtype=torch.bfloat16)
    query = query.to(torch.float8_e4m3fn)
    for rank in range(world):
        length = 512 + rank * interleave + 3
        global_kv = torch.randn(length, 576, device="cuda", dtype=torch.bfloat16)
        global_kv = global_kv.to(torch.float8_e4m3fn)
        positions = torch.arange(length, device="cuda")
        global_bounds = length - q_len + torch.arange(1, q_len + 1, device="cuda")
        owners = (positions // interleave) % world
        local_positions = positions[owners == rank]
        local_kv = global_kv[local_positions]
        num_pages = math.ceil(local_kv.shape[0] / 64)
        cache = torch.zeros(
            num_pages, 64, 576, device="cuda", dtype=torch.float8_e4m3fn
        )
        cache.view(-1, 576)[: local_kv.shape[0]] = local_kv
        table_width = math.ceil(num_pages / 2) * 2
        table = torch.zeros(1, table_width, device="cuda", dtype=torch.int32)
        table[0, :num_pages] = torch.arange(num_pages, device="cuda", dtype=torch.int32)

        expected = torch.empty(1, q_len, heads, 512, device="cuda")
        expected_lse = torch.empty(1, q_len, heads, device="cuda")
        visible = torch.empty(1, q_len, heads, device="cuda")
        for row, bound in enumerate(global_bounds):
            count = int((local_positions < bound).sum())
            logits = query[0, row].float() @ local_kv[:count].float().T
            logits *= 192**-0.5
            expected[0, row] = logits.softmax(-1) @ local_kv[:count, :512].float()
            expected_lse[0, row] = logits.logsumexp(-1) / math.log(2)
            visible[0, row] = count

        kwargs = dict(
            query=query,
            kv_cache=cache,
            workspace_buffer=workspace,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=table,
            seq_lens=torch.tensor(
                [local_kv.shape[0]], device="cuda", dtype=torch.int32
            ),
            max_seq_len=local_kv.shape[0],
            softmax_scale=192**-0.5,
            is_var_seq=False,
            causal_mask=True,
            cp_world=world,
            cp_rank=rank,
            cp_interleave_size=interleave,
            causal_seqs=torch.tensor([length], device="cuda", dtype=torch.int32),
            return_lse=True,
        )
        output, lse = tokenspeed_mla_decode(**kwargs)
        _check_output(output, expected, "fp8")
        torch.testing.assert_close(lse, expected_lse, atol=0.05, rtol=0.001)
        _, lse = tokenspeed_mla_decode(
            **dict(kwargs, query=torch.zeros_like(query)),
        )
        torch.testing.assert_close(lse, visible.log2(), atol=2e-5, rtol=1e-5)
        print(
            f"DCP verified: rank={rank} world={world} interleave={interleave}",
            flush=True,
        )


def _check_reducer_variants(partial_fp16):
    import tokenspeed_mla.mla_decode as decode

    decode._FP16_PARTIALS = partial_fp16

    torch.backends.cuda.matmul.allow_tf32 = False
    original_compile = decode._get_compiled_mla_kernel
    workspace = torch.zeros(256 * 1024**2, dtype=torch.int8, device="cuda")
    for case, capacity in [(_Case(1, 8192, 12, 4), 64), (_Case(1, 8192, 96, 1), 32)]:
        q, kv, tables, lengths = _make_inputs(case, "fp8", False, "cuda")
        q.zero_()  # Uniform attention has a closed-form base-2 LSE.
        output_scale = 0.375
        expected_out = _reference_mla(q, kv, tables, lengths, [0]) * output_scale
        visible = (
            case.kv_len - case.q_len + torch.arange(1, case.q_len + 1, device="cuda")
        )
        expected_lse = (
            visible.float().log2()[None, :, None].expand(1, case.q_len, case.heads)
        )
        for pdl in (False, True):
            reference_out = reference_lse = None
            for bands, max_splits in [
                (1, 256),
                (1, capacity),
                (1, capacity + 1),
                (2, capacity),
                (4, capacity),
            ]:
                # Exercise the original full-capacity reducer and all new
                # topologies through the same wrapper/cache in one process.
                def compile_variant(*args, **kwargs):
                    kwargs.update(reducer_d_tiles=bands, reducer_max_splits=max_splits)
                    return original_compile(*args, **kwargs)

                decode._get_compiled_mla_kernel = compile_variant
                output, lse = decode.tokenspeed_mla_decode(
                    query=q,
                    kv_cache=kv,
                    workspace_buffer=workspace,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    block_tables=tables,
                    seq_lens=lengths,
                    max_seq_len=case.kv_len,
                    softmax_scale=192**-0.5,
                    output_scale=output_scale,
                    return_lse=True,
                    is_var_seq=False,
                    enable_pdl=pdl,
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(lse, expected_lse, atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(
                    output.float(), expected_out, atol=0.001, rtol=0.05
                )
                if reference_out is None:
                    reference_out, reference_lse = output.clone(), lse.clone()
                else:
                    torch.testing.assert_close(output, reference_out, atol=0, rtol=0)
                    torch.testing.assert_close(lse, reference_lse, atol=0, rtol=0)


def _check_reducer_capacity_preserves_outputs(q_len, causal_mask):
    import tokenspeed_mla.mla_decode as decode

    heads, page_size, max_seq_len = 12, 64, 32776
    original_compile = decode._get_compiled_mla_kernel
    original_splits = decode._get_split_kv_and_workspace_size
    selected = {}

    def record_splits(*args):
        result = original_splits(*args)
        selected[args[0]] = result[0]
        return result

    def compile_with(capacity):
        def compile_variant(*args, **kwargs):
            kwargs["reducer_max_splits"] = capacity(selected[batch])
            return original_compile(*args, **kwargs)

        return compile_variant

    decode._get_split_kv_and_workspace_size = record_splits
    workspace = torch.empty(512 * 1024**2, dtype=torch.int8, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(7)
    pattern = (1, 9, 64, 127, 128, 129, 300, 1000, 2048, 4097, 8192, 16000, 32768)
    split_counts = set()
    cases = [(batch, 1) for batch in (1, 2, 3, 4, 5, 6, 8, 11, 12, 16, 24, 32, 48, 64)]
    # Explicit minimums select every other reachable split count at batch 64.
    cases += [(64, minimum) for minimum in range(2, 33)]
    # Two requests per SM leave each one split on every tiler.
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    cases.append((2 * sms, 1))
    for batch, min_split_kv in cases:
        lengths = [max(q_len, pattern[(b * 5) % len(pattern)]) for b in range(batch)]
        pages = [math.ceil(length / page_size) for length in lengths]
        query = torch.randn(
            batch, q_len, heads, 576, generator=generator, device="cuda"
        ).to(torch.float8_e4m3fn)
        kv = torch.randn(
            sum(pages), page_size, 576, generator=generator, device="cuda"
        ).to(torch.float8_e4m3fn)
        tables = torch.zeros(
            batch, math.ceil(max_seq_len / 128) * 2, dtype=torch.int32, device="cuda"
        )
        first = 0
        for row, count in enumerate(pages):
            tables[row, :count] = torch.arange(first, first + count, device="cuda")
            first += count
        kwargs = dict(
            query=query,
            kv_cache=kv,
            workspace_buffer=workspace,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=tables,
            seq_lens=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
            max_seq_len=max_seq_len,
            softmax_scale=192**-0.5,
            causal_mask=causal_mask,
            return_lse=True,
            min_split_kv=min_split_kv,
        )
        results = []
        # The 8-split floor, the previous floor of 4, and the largest capacity.
        for compile_variant in (
            original_compile,
            compile_with(lambda splits: max(4, 1 << (splits - 1).bit_length())),
            compile_with(lambda _: 256),
        ):
            # Poisoned partials past each row's split count must stay unread.
            workspace.fill_(-1)
            decode._get_compiled_mla_kernel = compile_variant
            results.append(decode.tokenspeed_mla_decode(**kwargs))
            decode._get_compiled_mla_kernel = original_compile
        split_counts.add(selected[batch])
        for out, lse in results[1:]:
            assert torch.equal(results[0][0], out), (batch, min_split_kv)
            assert torch.equal(results[0][1], lse), (batch, min_split_kv)
    assert 1 in split_counts and len(split_counts) >= 16, sorted(split_counts)


def _call_sm107_decode(**kwargs):
    """Cover public FP8 dispatch and explicitly select M256 for BF16 output."""
    import tokenspeed_mla.mla_decode as decode

    if kwargs["out"].dtype == torch.float8_e4m3fn:
        return decode.tokenspeed_mla_decode(**kwargs)
    query = kwargs.pop("query")
    kv_cache = kwargs.pop("kv_cache")
    rank = kwargs.pop("kv_lora_rank")
    rope_dim = kwargs.pop("qk_rope_head_dim")
    return decode._sm107_fp8_out_decode(
        q_latent=query[..., :rank],
        q_rope=query[..., rank : rank + rope_dim],
        c_latent=kv_cache[..., :rank],
        c_rope=kv_cache[..., rank : rank + rope_dim],
        page_size=kv_cache.shape[1],
        compute_capability=torch.cuda.get_device_capability(query.device),
        **kwargs,
    )


def _check_sm107_output_gpu(
    case, variable_kv, causal_mask, min_split_kv, fp16_softmax, output_dtype
):
    import tokenspeed_mla.mla_decode as decode

    # Each GPU check has its own process; compiler/runtime warnings must fail it.
    warnings.simplefilter("error")
    # None exercises the public default with the FP32 accuracy tolerances.
    if fp16_softmax is not None:
        decode._SM107_FP16_SOFTMAX = fp16_softmax

    q, kv, tables, lengths = _make_inputs(case, "fp8", variable_kv, "cuda")
    plan = decode._plan_sm107_decode(
        case.batch,
        case.q_len * case.heads,
        512,
        case.kv_len,
        min_split_kv,
        output_dtype,
    )
    workspace_bytes = plan.workspace_size
    # Guard the planned size. A pair grid must not write padded M256 partials.
    storage = torch.full((workspace_bytes + 256,), -1, dtype=torch.int8, device="cuda")
    workspace = storage[:workspace_bytes]
    output_elements = case.batch * case.q_len * case.heads * 512
    out_storage = torch.empty(
        output_elements + 64,
        dtype=output_dtype,
        device="cuda",
    )
    # A partial M tile must not write beyond the caller's output tensor.
    out_storage.view(torch.uint8).fill_(0xA5)
    out = out_storage[:output_elements].view(case.batch, case.q_len, case.heads, 512)
    kwargs = dict(
        query=q,
        kv_cache=kv,
        workspace_buffer=workspace,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=tables,
        seq_lens=lengths,
        max_seq_len=case.kv_len,
        softmax_scale=192**-0.5,
        output_scale=1.0,
        out=out,
        is_var_seq=variable_kv,
        causal_mask=causal_mask,
        window_left=-1,
        enable_pdl=True,
        return_lse=True,
        causal_seqs=None,
        cp_world=1,
        cp_rank=0,
        min_split_kv=min_split_kv,
        local_visible_lens=None,
    )
    # Reference with Q and K positions laid out as in _reference_mla.
    expected, expected_lse = [], []
    for b in range(case.batch):
        length = int(lengths[b])
        page_ids = tables[b, : math.ceil(length / kv.shape[1])].long()
        cache = kv.view(torch.uint8)[page_ids].view(kv.dtype)
        cache = cache.reshape(-1, 576)[:length].float()
        logits = (q[b].float() @ cache.T) * 192**-0.5
        if causal_mask:
            visible = length - case.q_len + torch.arange(case.q_len, device="cuda") + 1
            mask = torch.arange(length, device="cuda")[None, :] < visible[:, None]
            logits.masked_fill_(~mask[:, None, :], float("-inf"))
        expected.append(torch.softmax(logits, dim=-1) @ cache[:, :512])
        expected_lse.append(torch.logsumexp(logits, dim=-1) / math.log(2))
    expected = torch.stack(expected)
    expected_lse = torch.stack(expected_lse)

    def check(lse):
        # LSE pins the mask: at small K a key that should be hidden shifts it
        # far more than the tolerance; FP16 row sums cost some LSE precision.
        # P remains FP8 even when the final output is BF16.
        lse_atol = 1e-2 if fp16_softmax else 1e-3
        torch.testing.assert_close(lse, expected_lse, atol=lse_atol, rtol=1e-4)
        if output_dtype == torch.bfloat16:
            # Share Blackwell's FP8-input/BF16-output accuracy checks.
            _check_output(out, expected, "fp8")
        else:
            actual = out.float()
            torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.13)
            relative_rmse = (actual - expected).square().mean().sqrt() / (
                expected.square().mean().sqrt()
            )
            assert relative_rmse < 0.05, f"Relative RMSE too large: {relative_rmse:.6f}"
        assert torch.all(out_storage[output_elements:].view(torch.uint8) == 0xA5)
        assert torch.all(storage[workspace_bytes:] == -1)

    result, lse = _call_sm107_decode(**kwargs)
    assert result.data_ptr() == out.data_ptr()
    torch.cuda.synchronize()
    check(lse)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _, lse = _call_sm107_decode(**kwargs)
    out.fill_(0.0)
    # Consecutive replays exercise stage recycling without host synchronization.
    for _ in range(8):
        graph.replay()
    torch.cuda.synchronize()
    check(lse)


def _check_sm107_partial_scale_gpu():
    import tokenspeed_mla.mla_decode as decode
    import tvm_ffi
    from cutlass import Float32, Int32

    # Exactly representable split means cancel before a large output scale.
    # Storing the scaled values in FP16 would overflow both signs.
    length = 16384
    q = torch.zeros((1, 4, 96, 576), dtype=torch.float8_e4m3fn, device="cuda")
    kv = torch.full((length // 64, 64, 576), 4.0, device="cuda")
    kv[length // 128 :] *= -1
    kv = kv.to(q.dtype)
    tables = torch.arange(length // 64, dtype=torch.int32, device="cuda")[None]
    lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
    for compact in (True, False):
        decode._FP16_PARTIALS = compact
        plan = decode._plan_sm107_decode(1, 384, 512, length, 1, q.dtype)
        assert plan.partial_fp16 == compact
        storage = torch.full(
            (plan.workspace_size + 256,), -1, device="cuda", dtype=torch.int8
        )
        out = torch.empty((1, 4, 96, 512), device="cuda", dtype=q.dtype)
        output, lse = decode.tokenspeed_mla_decode(
            query=q,
            kv_cache=kv,
            workspace_buffer=storage[: plan.workspace_size],
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=tables,
            seq_lens=lengths,
            max_seq_len=length,
            softmax_scale=192**-0.5,
            output_scale=65536.0,
            out=out,
            is_var_seq=False,
            causal_mask=False,
            min_split_kv=1,
            enable_pdl=False,
            return_lse=True,
        )
        assert torch.count_nonzero(output.float()) == 0
        torch.testing.assert_close(lse, torch.full_like(lse, 14.0), rtol=0, atol=1e-5)
        assert torch.all(storage[plan.workspace_size :] == -1)

    # A direct kernel launch can enable FP16 partials without allocating
    # scratch. With no reducer the main kernel must apply the scale.
    direct = decode._get_compiled_sm107_mla_kernel(
        page_size=64,
        num_heads=96,
        seq_len_q=4,
        is_var_seq=True,
        causal_mask=False,
        is_workspace_size_zero=True,
        use_pdl=False,
        use_fp16_softmax=False,
        reducer_max_splits=8,
        output_dtype=q.dtype,
        m_tile=128,
        partial_fp16=True,
        pair_tail=False,
    )
    lengths.fill_(64)
    with tvm_ffi.use_torch_stream():
        direct(
            q[..., :512],
            q[..., 512:],
            kv[..., :512],
            kv[..., 512:],
            tables,
            out,
            lse,
            None,
            Int32(1),
            Int32(0),
            lengths,
            None,
            Float32(192**-0.5),
            Float32(2.0),
        )
    assert torch.all(out.float() == 8.0)
    assert torch.all(lse == 6.0)


def _check_sm107_pair_tail_gpu():
    import tokenspeed_mla.mla_decode as decode

    # Exercise both split and direct M256 stores using the same compiled kernel.
    dtype = torch.float8_e4m3fn
    compiled = decode._get_compiled_sm107_mla_kernel
    for batch in (16, 64):
        before = compiled.cache_info().misses
        _check_sm107_output_gpu(_Case(batch, 65537, 96, 4), True, True, 1, None, dtype)
        if batch == 64:
            assert compiled.cache_info().misses == before
    # Cover the entire unsplit wide walk and the short tail in one launch.
    _check_sm107_output_gpu(_Case(64, 131072, 96, 4), False, True, 1, None, dtype)
    # A partially occupied M128 tail, with different page geometry.
    _check_sm107_output_gpu(
        _Case(16, 65536, 80, 4, page_size=128), True, False, 1, None, dtype
    )
    _check_sm107_output_gpu(_Case(4, 131072, 96, 4), True, True, 1, None, dtype)
    _check_sm107_output_empty_rows_gpu(96, 1, False, dtype, 65536)


def _check_sm107_mixed_schedules_gpu():
    import tokenspeed_mla.mla_decode as decode

    # Change the number of direct and split requests within one binary.
    compiled = decode._get_compiled_sm107_mla_kernel
    dtype = torch.float8_e4m3fn
    seen = set()
    for batch, kv_len in ((16, 65536), (4, 65536), (15, 65536), (4, 65537)):
        before = compiled.cache_info().misses
        _check_sm107_output_gpu(_Case(batch, kv_len, 96, 8), True, True, 1, None, dtype)
        # A batch that fits whole clusters runs unsplit on some devices. That
        # launch has no workspace, which selects a separate binary.
        plan = decode._plan_sm107_decode(batch, 96 * 8, 512, kv_len, 1, dtype)
        unsplit = plan.workspace_size == 0
        if unsplit in seen:
            assert compiled.cache_info().misses == before
        seen.add(unsplit)


def _check_sm107_retained_max_gpu(min_split_kv, fp16_softmax, tile_scores):
    import tokenspeed_mla.mla_decode as decode

    warnings.simplefilter("error")
    decode._SM107_FP16_SOFTMAX = fp16_softmax
    batch, q_len, heads, k_len = 64, 4, 96, 512
    q = torch.zeros((batch, q_len, heads, 576), device="cuda")
    q[..., 0] = 1.0
    kv = torch.zeros((batch, k_len, 576), device="cuda")
    # The smaller steps retain the maximum at both 4 and 8 log2 units; the
    # larger steps retain it only at 8. Tile 2 exceeds both thresholds.
    # P and LSE must use the same normalization base on the final tile too.
    scores = torch.tensor(tile_scores, device="cuda").repeat_interleave(128)
    kv[..., 0] = scores
    kv[..., 1:] = torch.linspace(-1.0, 1.0, k_len, device="cuda")[:, None]
    q, kv = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)
    logits = scores[None, :].expand(q_len, k_len).clone()
    visible = k_len - q_len + torch.arange(q_len, device="cuda") + 1
    logits.masked_fill_(
        torch.arange(k_len, device="cuda")[None, :] >= visible[:, None], -math.inf
    )
    expected = (torch.softmax(logits, dim=-1) @ kv[0, :, :512].float()) * 0.25
    expected_lse = torch.logsumexp(logits, dim=-1) / math.log(2)
    out = torch.empty((batch, q_len, heads, 512), dtype=q.dtype, device="cuda")
    workspace = torch.empty(256 * 1024**2, dtype=torch.int8, device="cuda")
    tables = torch.arange(
        batch * k_len // 64, device="cuda", dtype=torch.int32
    ).reshape(batch, -1)
    lengths = torch.full((batch,), k_len, device="cuda", dtype=torch.int32)

    def run():
        return decode.tokenspeed_mla_decode(
            q,
            kv.reshape(-1, 64, 576),
            workspace,
            512,
            64,
            tables,
            lengths,
            k_len,
            1.0,
            output_scale=0.25,
            out=out,
            is_var_seq=False,
            causal_mask=True,
            enable_pdl=True,
            return_lse=True,
            min_split_kv=min_split_kv,
        )

    def check(lse):
        torch.testing.assert_close(
            out.float(),
            expected[None, :, None, :].expand_as(out),
            atol=0.02,
            rtol=0.04,
        )
        torch.testing.assert_close(
            lse,
            expected_lse[None, :, None].expand_as(lse),
            atol=1e-2 if fp16_softmax else 1e-4,
            rtol=1e-4,
        )

    _, lse = run()
    check(lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, lse = run()
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    check(lse)


def _check_sm107_output_empty_rows_gpu(
    heads, min_split_kv, fp16_softmax, output_dtype, max_seq_len
):
    import tokenspeed_mla.mla_decode as decode

    warnings.simplefilter("error")
    decode._SM107_FP16_SOFTMAX = fp16_softmax

    # H12 exercises a dedicated pair on FP8 output. K = 0 rows and K < q_len
    # rows have query tokens with no visible key; 5-page tables end inside the
    # last 128-token tile. H=96 packs 384 rows, so the last M tile is half full.
    case = _Case(64, 300, heads, 4)
    q, kv, tables, _ = _make_inputs(case, "fp8", False, "cuda")
    tables = tables[:, :5].contiguous()
    lengths = torch.tensor(
        [(0, 2, 300, 129, 65, 0, 1, 257)[b % 8] for b in range(case.batch)],
        dtype=torch.int32,
        device="cuda",
    )
    out = torch.full(
        (case.batch, case.q_len, case.heads, 512),
        float("nan"),
        dtype=output_dtype,
        device="cuda",
    )
    _, lse = _call_sm107_decode(
        query=q,
        kv_cache=kv,
        workspace_buffer=torch.zeros(256 * 1024**2, dtype=torch.int8, device="cuda"),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=tables,
        seq_lens=lengths,
        max_seq_len=max_seq_len,
        softmax_scale=192**-0.5,
        output_scale=1.0,
        out=out,
        is_var_seq=True,
        causal_mask=True,
        window_left=-1,
        enable_pdl=True,
        return_lse=True,
        causal_seqs=None,
        cp_world=1,
        cp_rank=0,
        min_split_kv=min_split_kv,
        local_visible_lens=None,
    )
    torch.cuda.synchronize()

    expected = torch.zeros(out.shape, device="cuda")
    expected_lse = torch.full(lse.shape, float("-inf"), device="cuda")
    for b in range(case.batch):
        length = int(lengths[b])
        visible = length - case.q_len + torch.arange(case.q_len, device="cuda") + 1
        if length == 0:
            continue
        cache = kv.view(torch.uint8)[tables[b, : math.ceil(length / 64)].long()]
        cache = cache.view(kv.dtype).reshape(-1, 576)[:length].float()
        logits = (q[b].float() @ cache.T) * 192**-0.5
        mask = torch.arange(length, device="cuda")[None, :] < visible[:, None]
        logits.masked_fill_(~mask[:, None, :], float("-inf"))
        rows = visible > 0
        expected[b, rows] = torch.softmax(logits[rows], dim=-1) @ cache[:, :512]
        expected_lse[b, rows] = torch.logsumexp(logits[rows], dim=-1) / math.log(2)

    lse_atol = 1e-2 if fp16_softmax else 1e-3
    torch.testing.assert_close(lse, expected_lse, atol=lse_atol, rtol=1e-4)
    if output_dtype == torch.bfloat16:
        _check_output(out, expected, "fp8")
    else:
        torch.testing.assert_close(out.float(), expected, atol=0.1, rtol=0.13)
    empty_rows = torch.isneginf(expected_lse)
    assert torch.all(out.float()[empty_rows] == 0)


def _gpu_worker(check, arguments, send):
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            check(*arguments)
        send.send(
            "\n".join(str(warning.message) for warning in observed)
            if observed
            else None
        )
    except Exception:
        send.send(traceback.format_exc())
    finally:
        send.close()


def _run_gpu_check(check, arguments, timeout):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("Requires SM100, SM103 or SM107")
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_gpu_worker, args=(check, arguments, send))
    process.start()
    send.close()
    try:
        assert receive.poll(timeout), f"{check.__name__} timed out after {timeout}s"
        # Pytest assertion rewriting can re-evaluate a walrus expression on failure.
        error = receive.recv()
        assert error is None, error
    finally:
        receive.close()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()


def _raise_gpu_worker_error():
    raise RuntimeError("GPU worker error must reach the parent")


def test_gpu_worker_reports_original_error(monkeypatch):
    # Exercise the real process/pipe protocol without requiring a GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    with pytest.raises(AssertionError, match="GPU worker error must reach the parent"):
        _run_gpu_check(_raise_gpu_worker_error, (), 30)


@pytest.mark.parametrize(
    "invalid", ["dtype", "shape", "strides", "fp16", "window", "cp"]
)
def test_local_visible_lengths_reject_unsupported_inputs(invalid):
    from tokenspeed_mla import tokenspeed_mla_decode

    visible = torch.zeros((1, 4), dtype=torch.int32)
    query = torch.zeros((1, 4, 16, 576), dtype=torch.bfloat16)
    extra = {}
    if invalid == "dtype":
        visible = visible.to(torch.int64)
    elif invalid == "shape":
        visible = visible[:, :1]
    elif invalid == "strides":
        visible = torch.zeros((1, 8), dtype=torch.int32)[:, ::2]
    elif invalid == "fp16":
        query = query.to(torch.float16)
    elif invalid == "window":
        extra["window_left"] = 128
    elif invalid == "cp":
        extra["cp_world"] = 2
    with pytest.raises(ValueError, match="local_visible_lens"):
        tokenspeed_mla_decode(
            query,
            torch.zeros((1, 64, 576), dtype=query.dtype),
            torch.empty(0, dtype=torch.int8),
            512,
            64,
            torch.zeros((1, 2), dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            64,
            192**-0.5,
            local_visible_lens=visible,
            **extra,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        "fp8_output",
        "dtype",
        "shape",
        "fixed_seq",
        "window",
        "cp",
        "tasks_missing",
        "tasks_dtype",
        "tasks_shape",
        "tasks_strides",
        "tasks_capacity",
    ],
)
def test_per_request_split_counts_reject_unsupported_inputs(invalid):
    from tokenspeed_mla import tokenspeed_mla_decode

    query = torch.zeros((2, 4, 16, 576), dtype=torch.float8_e4m3fn)
    splits = torch.ones(2, dtype=torch.int32)
    extra = {
        "block_split_offsets": torch.zeros(3, dtype=torch.int32),
        "block_split_tasks": torch.zeros(2, dtype=torch.int64),
    }
    if invalid == "fp8_output":
        extra["out"] = torch.zeros((2, 4, 16, 512), dtype=torch.float8_e4m3fn)
    elif invalid == "dtype":
        splits = splits.to(torch.int64)
    elif invalid == "shape":
        splits = torch.ones(3, dtype=torch.int32)
    elif invalid == "fixed_seq":
        extra["is_var_seq"] = False
    elif invalid == "window":
        extra["window_left"] = 128
    elif invalid == "cp":
        extra["cp_world"] = 2
    elif invalid == "tasks_missing":
        extra["block_split_tasks"] = None
    elif invalid == "tasks_dtype":
        extra["block_split_tasks"] = torch.zeros(1, dtype=torch.int32)
    elif invalid == "tasks_shape":
        extra["block_split_tasks"] = torch.zeros((1, 1), dtype=torch.int64)
    elif invalid == "tasks_strides":
        extra["block_split_tasks"] = torch.zeros(4, dtype=torch.int64)[::2]
    elif invalid == "tasks_capacity":
        extra["block_split_tasks"] = torch.zeros(1, dtype=torch.int64)
    expected = (
        "block_split_tasks" if invalid.startswith("tasks_") else "block_split_kvs"
    )
    with pytest.raises(ValueError, match=expected):
        tokenspeed_mla_decode(
            query,
            torch.zeros((1, 64, 576), dtype=query.dtype),
            torch.empty(0, dtype=torch.int8),
            512,
            64,
            torch.zeros((2, 2), dtype=torch.int32),
            torch.ones(2, dtype=torch.int32),
            64,
            192**-0.5,
            block_split_kvs=splits,
            **extra,
        )


def test_per_request_split_schedule_stays_within_the_grid_limit(monkeypatch):
    import tokenspeed_mla.mla_decode as decode
    from tokenspeed_mla import tokenspeed_mla_decode

    # The schedule math needs only a device capability and an SM count.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setattr(decode, "get_num_sm", lambda device: 148)
    batch, heads, q_len, min_split_kv = 1025, 16, 1, 64
    # Natural sizing for this configuration packs 65600 chunks; the launch
    # grid's Y dimension stops at 65535.
    tasks = torch.zeros(
        decode.tokenspeed_mla_decode_task_capacity(
            batch, heads, q_len, min_split_kv, 148
        ),
        dtype=torch.int64,
    )
    workspace = torch.empty(
        decode.tokenspeed_mla_decode_workspace_size(
            batch, heads, q_len, 512, min_split_kv, 148
        ),
        dtype=torch.int8,
    )
    with pytest.raises(ValueError, match="65535"):
        tokenspeed_mla_decode(
            torch.zeros((batch, q_len, heads, 576), dtype=torch.float8_e4m3fn),
            torch.zeros((1, 64, 576), dtype=torch.float8_e4m3fn),
            workspace,
            512,
            64,
            torch.zeros((batch, 1), dtype=torch.int32),
            torch.ones(batch, dtype=torch.int32),
            8192,
            192**-0.5,
            min_split_kv=min_split_kv,
            block_split_kvs=torch.ones(batch, dtype=torch.int32),
            block_split_offsets=torch.zeros(batch + 1, dtype=torch.int32),
            block_split_tasks=tasks,
        )


def _check_per_request_split_gpu(
    heads, q_len, dtype_name, causal, large_workspace, batch
):
    import tokenspeed_mla.mla_decode as decode
    from tokenspeed_mla import tokenspeed_mla_decode, tokenspeed_mla_decode_split_kvs

    torch.backends.cuda.matmul.allow_tf32 = False
    # One long request among short ones, as in serving batches.
    pattern = [16384, 300, 5000, 129, 2048, 9000]
    lengths = [pattern[i % len(pattern)] for i in range(batch)]
    case = _Case(len(lengths), max(lengths), heads, q_len)
    q, kv, tables, _ = _make_inputs(case, dtype_name, False, "cuda")
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    splits = torch.empty_like(seq_lens)
    offsets = torch.empty(len(lengths) + 1, dtype=torch.int32, device="cuda")
    # A retained map can span more slots than the current batch needs.
    # Keep the uniform comparison below its 2 GiB workspace limit.
    plan_batch = 128 if large_workspace else batch
    min_split_kv = 4 if large_workspace else 8
    tasks = torch.empty(
        decode.tokenspeed_mla_decode_task_capacity(
            plan_batch, heads, q_len, min_split_kv, decode.get_num_sm(q.device)
        ),
        dtype=torch.int64,
        device="cuda",
    )
    split_args = dict(
        num_heads=heads,
        q_len=q_len,
        max_seq_len=case.kv_len,
        min_split_kv=min_split_kv,
        dtype=q.dtype,
    )
    uniform = torch.full_like(seq_lens, 4096)
    tokenspeed_mla_decode_split_kvs(uniform, splits, offsets, tasks, **split_args)
    (uniform_split,) = set(splits.tolist())
    assert uniform_split >= min_split_kv
    tokenspeed_mla_decode_split_kvs(seq_lens, splits, offsets, tasks, **split_args)
    counts = splits.tolist()
    width = decode._per_request_split_kv_width(case.kv_len, (128, 128), min_split_kv)
    assert width == 32
    assert min(counts) == 1 and max(counts) <= width
    assert counts.index(max(counts)) == 0 and counts[3] == 1
    # The uniform split's chunk total is kept, up to rounding each request up,
    # unless the longest request hits the grid width.
    batch = len(lengths)
    assert sum(counts) <= (uniform_split + 1) * batch
    assert counts[0] == width or sum(counts) >= uniform_split * batch

    workspace_bytes = decode.tokenspeed_mla_decode_workspace_size(
        len(lengths), heads, q_len, 512, min_split_kv, decode.get_num_sm(q.device)
    )
    rows = heads * q_len
    if rows > 128:
        rows = math.ceil(rows / 128) * 128
    bytes_per_slot = rows * 513 * 4
    grid_bytes = min(tasks.numel(), batch * width) * bytes_per_slot
    if large_workspace:
        # The last query tile starts above 2**31 FP32 elements even with
        # the workspace capped at the grid capacity.
        workspace_bytes = 9 << 30
        slots = min(workspace_bytes, grid_bytes) // bytes_per_slot
        assert (q_len - 1) * heads * slots * 512 > 2**31
    workspace = torch.empty(
        workspace_bytes,
        dtype=torch.int8,
        device="cuda",
    )
    unused = workspace[grid_bytes:]
    unused.fill_(-1)
    out = torch.empty(
        len(lengths),
        q_len,
        heads,
        512,
        dtype=torch.bfloat16 if dtype_name == "fp8" else q.dtype,
        device="cuda",
    )
    kwargs = dict(
        query=q,
        kv_cache=kv,
        workspace_buffer=workspace,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=tables,
        seq_lens=seq_lens,
        max_seq_len=case.kv_len,
        softmax_scale=192**-0.5,
        out=out,
        min_split_kv=min_split_kv,
        block_split_kvs=splits,
        block_split_offsets=offsets,
        block_split_tasks=tasks,
        causal_mask=causal,
    )
    indices = list(range(len(lengths))) if batch <= 6 else [0, 1, batch // 2, batch - 1]
    tokenspeed_mla_decode(**kwargs)
    torch.cuda.synchronize()

    def reference():
        if causal:
            return _reference_mla(q, kv, tables, seq_lens, indices)
        rows = []
        for i in indices:
            length = int(seq_lens[i])
            pages = tables[i, : math.ceil(length / 64)].long()
            cache = (
                kv.view(torch.uint8)[pages]
                .view(kv.dtype)
                .reshape(-1, 576)[:length]
                .float()
            )
            scores = q[i].float() @ cache.T * 192**-0.5
            rows.append(torch.softmax(scores, dim=-1) @ cache[:, :512])
        return torch.stack(rows)

    _check_output(out[indices], reference(), dtype_name)

    sliced_kwargs = {
        **kwargs,
        "query": q[1:],
        "block_tables": tables[1:],
        "seq_lens": seq_lens[1:],
        "block_split_kvs": splits[1:],
        "block_split_offsets": offsets[1:],
        "out": None,
    }
    sliced = tokenspeed_mla_decode(**sliced_kwargs)
    torch.cuda.synchronize()
    torch.testing.assert_close(sliced, out[1:], rtol=0, atol=0)

    # Uniform lengths get the uniform split, so the output is the uniform call's.
    tokenspeed_mla_decode_split_kvs(uniform, splits, offsets, tasks, **split_args)
    expected = tokenspeed_mla_decode(
        **{
            **kwargs,
            "seq_lens": uniform,
            "out": None,
            "block_split_kvs": None,
            "block_split_offsets": None,
            "block_split_tasks": None,
        }
    )
    tokenspeed_mla_decode(**{**kwargs, "seq_lens": uniform})
    torch.cuda.synchronize()
    assert torch.equal(out, expected)

    # Lengths and split counts refreshed in place between replays, no recompile.
    tokenspeed_mla_decode_split_kvs(seq_lens, splits, offsets, tasks, **split_args)
    misses = decode._get_compiled_mla_kernel.cache_info().misses
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        tokenspeed_mla_decode(**kwargs)
        captured_sliced = tokenspeed_mla_decode(**sliced_kwargs)
    seq_lens.copy_(seq_lens.flip(0))
    tokenspeed_mla_decode_split_kvs(seq_lens, splits, offsets, tasks, **split_args)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _check_output(out[indices], reference(), dtype_name)
    assert decode._get_compiled_mla_kernel.cache_info().misses == misses
    torch.testing.assert_close(captured_sliced, out[1:], rtol=0, atol=0)
    assert unused.eq(-1).all()


def _check_split_slice_gpu(dtype_name, partial_fp16):
    import tokenspeed_mla.mla_decode as decode

    decode._FP16_PARTIALS = partial_fp16
    case = _Case(2, 1024, 128, 96)
    q, kv, tables, lengths = _make_inputs(case, dtype_name, False, "cuda")
    q.zero_()  # Uniform logits give an independent prefix-mean and log2-LSE reference.
    lengths.copy_(torch.tensor([512, 96], dtype=torch.int32, device="cuda"))
    splits = torch.empty_like(lengths)
    offsets = torch.empty(3, dtype=torch.int32, device="cuda")
    tasks = torch.empty(
        decode.tokenspeed_mla_decode_task_capacity(
            2, case.heads, case.q_len, 1, decode.get_num_sm(q.device)
        ),
        dtype=torch.int64,
        device="cuda",
    )
    decode.tokenspeed_mla_decode_split_kvs(
        lengths,
        splits,
        offsets,
        tasks,
        num_heads=case.heads,
        q_len=case.q_len,
        max_seq_len=case.kv_len,
        min_split_kv=1,
        dtype=q.dtype,
    )
    assert splits.tolist() == [2, 1]
    workspace = torch.empty(
        3 * case.heads * case.q_len * 513 * 4, dtype=torch.int8, device="cuda"
    )
    for request in (0, 1):
        # Keep the full map: replanning either slice alone would choose one split.
        args = dict(
            query=q[request : request + 1],
            kv_cache=kv,
            workspace_buffer=workspace,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=tables[request : request + 1],
            seq_lens=lengths[request : request + 1],
            max_seq_len=case.kv_len,
            softmax_scale=192**-0.5,
            output_scale=1.75,
            is_var_seq=True,
            causal_mask=True,
            enable_pdl=True,
            return_lse=True,
            min_split_kv=1,
            block_split_kvs=splits[request : request + 1],
            block_split_offsets=offsets[request : request + 2],
            block_split_tasks=tasks,
        )
        decode.tokenspeed_mla_decode(**args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output, lse = decode.tokenspeed_mla_decode(**args)
            # A successor must observe direct writes even when the reducer skips.
            observed = output.clone()
        for length in ((512,) if request == 0 else (96, 0)):
            lengths[request] = length
            workspace.fill_(90)
            graph.replay()
            torch.cuda.synchronize()
            expected = (
                _reference_mla(q, kv, tables, lengths, [request]) * 1.75
                if length
                else torch.zeros_like(observed, dtype=torch.float32)
            )
            _check_output(observed, expected, dtype_name)
            visible = (
                length - case.q_len + torch.arange(1, case.q_len + 1, device="cuda")
            )
            expected_lse = torch.where(visible > 0, visible.float().log2(), -torch.inf)
            torch.testing.assert_close(
                lse,
                expected_lse[None, :, None].expand_as(lse),
                atol=2e-4,
                rtol=2e-4,
            )
            if request == 1:
                assert torch.all(workspace == 90)


def _check_local_visible_gpu(
    batch, heads, q_len, persistent, kv_len, dtype, partial_fp16, per_request
):
    import tokenspeed_mla.mla_decode as decode
    from tokenspeed_mla import tokenspeed_mla_decode, tokenspeed_mla_decode_split_kvs

    decode._FP16_PARTIALS = partial_fp16

    original_compile = decode._get_compiled_mla_kernel
    selections = []

    def record_compile(*args, **kwargs):
        selections.append(kwargs["is_workspace_size_zero"])
        return original_compile(*args, **kwargs)

    decode._get_compiled_mla_kernel = record_compile

    torch.backends.cuda.matmul.allow_tf32 = False
    case = _Case(batch, kv_len, heads, q_len)
    q, kv, tables, lengths = _make_inputs(case, dtype, False, "cuda")
    visible = torch.empty((batch, q_len), dtype=torch.int32, device="cuda")
    workspace_bytes = 64 * 1024**2
    if per_request:
        workspace_bytes = decode.tokenspeed_mla_decode_workspace_size(
            batch, heads, q_len, 512, 1, decode.get_num_sm(q.device)
        )
    workspace = torch.empty(workspace_bytes, dtype=torch.int8, device="cuda")
    out = torch.empty((batch, q_len, heads, 512), dtype=torch.bfloat16, device="cuda")
    splits = torch.empty_like(lengths) if per_request else None
    offsets = (
        torch.empty(batch + 1, dtype=torch.int32, device="cuda")
        if per_request
        else None
    )

    tasks = (
        torch.empty(
            decode.tokenspeed_mla_decode_task_capacity(
                batch, heads, q_len, 1, decode.get_num_sm(q.device)
            ),
            dtype=torch.int64,
            device="cuda",
        )
        if per_request
        else None
    )

    def refresh_splits():
        if splits is not None:
            tokenspeed_mla_decode_split_kvs(
                lengths,
                splits,
                offsets,
                tasks,
                num_heads=heads,
                q_len=q_len,
                max_seq_len=kv_len,
                min_split_kv=1,
                dtype=q.dtype,
            )

    kwargs = dict(
        query=q,
        kv_cache=kv,
        workspace_buffer=workspace,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=tables,
        seq_lens=lengths,
        max_seq_len=case.kv_len,
        softmax_scale=192**-0.5,
        out=out,
        is_var_seq=not persistent,
        causal_mask=True,
        return_lse=True,
        local_visible_lens=visible,
        block_split_kvs=splits,
        block_split_offsets=offsets,
        block_split_tasks=tasks,
    )
    boundaries = [0, 1, 63, 64, 65, 127, 128, 129, 257, kv_len]
    initial = torch.tensor(
        [
            sorted(boundaries[(b + t) % len(boundaries)] for t in range(q_len))
            for b in range(batch)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    # Small batches must cover long visible prefixes as well as empty early rows.
    if batch == 1:
        initial[0] = torch.tensor(
            ([129] if q_len == 1 else [0] * (q_len - 2) + [kv_len - 65, kv_len]),
            dtype=torch.int32,
            device="cuda",
        )
    visible.copy_(initial)
    refresh_splits()
    tokenspeed_mla_decode(**kwargs)
    assert selections[-1] == (
        batch == 128 and not per_request
    ), "Expected direct/split-KV coverage changed"
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refresh_splits()
        captured_out, captured_lse = tokenspeed_mla_decode(**kwargs)

    for state in ("mixed", "zero_k", "empty_rows", "restored"):
        lengths.fill_(case.kv_len)
        visible.copy_(initial)
        if state == "zero_k":
            lengths[::2] = 0
            visible[::2] = 0
        elif state == "empty_rows":
            visible.zero_()
        expected = torch.zeros_like(out, dtype=torch.float32)
        expected_lse = torch.full((batch, q_len, heads), -torch.inf, device="cuda")
        for b in range(batch):
            keys = (
                kv.view(torch.uint8)[
                    tables[b, : math.ceil(case.kv_len / kv.shape[1])].long()
                ]
                .view(kv.dtype)
                .reshape(-1, 576)
                .float()
            )
            for t, count in enumerate(visible[b].tolist()):
                if count:
                    scores = q[b, t].float() @ keys[:count].T * (192**-0.5)
                    expected[b, t] = scores.softmax(-1) @ keys[:count, :512]
                    expected_lse[b, t] = scores.logsumexp(-1) * math.log2(math.e)
        # Poison old outputs/workspace to expose skipped writes on graph replay.
        workspace.fill_(127)
        out.fill_(torch.nan)
        # Explicit local bounds also override the noncausal path. The captured
        # causal variant must produce the same result for these same bounds.
        kwargs["causal_mask"] = state != "restored"
        refresh_splits()
        eager_out, eager_lse = tokenspeed_mla_decode(**kwargs)
        torch.cuda.synchronize()
        _check_output(eager_out, expected, dtype)
        torch.testing.assert_close(eager_lse, expected_lse, atol=2e-4, rtol=2e-4)
        workspace.fill_(127)
        out.fill_(torch.nan)
        captured_lse.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        _check_output(captured_out, expected, dtype)
        torch.testing.assert_close(captured_lse, expected_lse, atol=2e-4, rtol=2e-4)
        empty = visible == 0
        assert torch.count_nonzero(captured_out[empty]) == 0
        assert torch.isneginf(captured_lse[empty]).all()


class TestGPU:
    @pytest.mark.parametrize(
        "dtype_name,partial_fp16",
        [("fp8", False), ("fp8", True), ("bf16", False), ("fp16", False)],
    )
    def test_split_slices_preserve_partials_and_direct_outputs(
        self, dtype_name, partial_fp16
    ):
        _run_gpu_check(_check_split_slice_gpu, (dtype_name, partial_fp16), 180)

    @pytest.mark.parametrize(
        "dtype,partial_fp16", [("bf16", False), ("fp8", False), ("fp8", True)]
    )
    @pytest.mark.parametrize(
        "batch,heads,q_len,persistent,kv_len,per_request",
        [
            (1, 96, 1, False, 385, False),
            (1, 16, 4, False, 385, False),
            (1, 96, 5, True, 385, False),
            (128, 16, 4, False, 385, False),
            (128, 96, 5, True, 385, False),
            (1, 16, 4, False, 65537, False),
            (1, 96, 4, False, 65537, False),
            (3, 96, 4, False, 16384, True),
            (2, 16, 4, False, 385, True),
            (1, 128, 1, False, 385, True),
            (256, 128, 1, False, 4096, True),
            (64, 128, 4, False, 4096, True),
        ],
    )
    def test_local_visible_lengths(
        self, batch, heads, q_len, persistent, kv_len, per_request, dtype, partial_fp16
    ):
        _run_gpu_check(
            _check_local_visible_gpu,
            (batch, heads, q_len, persistent, kv_len, dtype, partial_fp16, per_request),
            600,
        )

    @pytest.mark.parametrize(
        "case,variable_kv,min_split_kv",
        [
            (_Case(1, 1024, heads, q_len), False, 1)
            for heads, q_len in itertools.product((6, 12, 24, 48, 96, 128), (1, 4, 8))
        ]
        + [
            (_Case(4, 1024, 12, 8), False, 1),
            (_Case(1, 1024, 128, 2), False, 1),
            (_Case(10, 385, 96, 8), True, 1),
            (_Case(128, 384, 96, 1), False, 1),
            # Exercise all reducer bands and both static capacities (32 and 64).
            (_Case(1, 16384, 48, 1), False, 1),
            (_Case(1, 16384, 96, 1), False, 1),
            (_Case(1, 16512, 6, 1), False, 1),
            # Normalizing to one split must take the workspace-free kernel path.
            (_Case(1, 128, 96, 1), False, 1),
            # FP32 partial outputs occupy 256/512 MiB. Multiplying their
            # element count by 32 bits overflows Int32 above 256 MiB.
            (_Case(32, 1024, 96, 5), False, 8),
            (_Case(64, 1024, 96, 5), False, 8),
            (_Case(64, 1024, 96, 5), False, 1),
        ],
        ids=lambda value: value.name if isinstance(value, _Case) else None,
    )
    @pytest.mark.parametrize("partial_fp16", [False, True])
    def test_fp8_decode_accuracy_and_cuda_graph(
        self, case, variable_kv, min_split_kv, partial_fp16
    ):
        _run_gpu_check(
            _check_decode_gpu,
            (case, variable_kv, "fp8", partial_fp16, min_split_kv),
            180,
        )

    @pytest.mark.parametrize(
        "case,variable_kv,min_split_kv",
        [
            (_Case(1, 1024, 128, 1), False, 1),
            (_Case(1, 1024, 16, 4), False, 1),
            (_Case(4, 385, 96, 8), True, 1),
            (_Case(1, 16384, 96, 1), False, 1),
            (_Case(128, 128, 16, 4), False, 1),
            # FP32 partials cross the 256 MiB bit-offset overflow boundary.
            (_Case(64, 5, 64, 4), False, 8),
            (_Case(64, 1024, 64, 4), True, 8),
            (_Case(32, 8, 64, 8), False, 16),
        ],
        ids=lambda value: value.name if isinstance(value, _Case) else None,
    )
    def test_bf16_decode_accuracy_and_cuda_graph(self, case, variable_kv, min_split_kv):
        # BF16 partials are always acc_dtype; the fp16 flag is FP8-only.
        _run_gpu_check(
            _check_decode_gpu, (case, variable_kv, "bf16", False, min_split_kv), 180
        )

    @pytest.mark.parametrize("page_size", [32, 64, 128])
    @pytest.mark.parametrize("variable_kv", [False, True])
    def test_blackwell_shared_kv_ring(self, page_size, variable_kv):
        # Exercise ring wraparound and partial last tiles on both schedules.
        case = _Case(16, 32775, 96, 4, page_size)
        _run_gpu_check(_check_decode_gpu, (case, variable_kv, "fp8", False, 1), 180)

    def test_fp8_page_table_offsets_above_int32(self):
        _run_gpu_check(_check_wide_page_table_gpu, (), 180)

    def test_fp8_matching_splits_preserve_output_and_lse_bits(self):
        _run_gpu_check(_check_fp8_split_parity_gpu, (), 180)

    def test_packed_q_outputs_lse_tails_and_folded_paths(self):
        _run_gpu_check(_check_packed_gpu, (), 600)

    @pytest.mark.parametrize(
        "heads,q_len,causal,large_workspace,batch",
        [
            (32, 4, True, False, 8),
            (96, 4, True, False, 6),
            (64, 1, True, False, 6),
            (16, 4, False, False, 6),
            (128, 1, True, False, 6),
            (128, 64, True, True, 18),
            (96, 4, True, False, 64),
            (128, 4, True, False, 37),
            (128, 4, True, False, 128),
        ],
    )
    @pytest.mark.parametrize("dtype_name", ["fp8", "bf16", "fp16"])
    def test_per_request_split_counts(
        self, heads, q_len, dtype_name, causal, large_workspace, batch
    ):
        _run_gpu_check(
            _check_per_request_split_gpu,
            (heads, q_len, dtype_name, causal, large_workspace, batch),
            600,
        )

    @pytest.mark.parametrize("interleave", [1, 64], ids=["strided", "block64"])
    def test_packed_q_preserves_sliding_window_and_dcp_masks(self, interleave):
        _run_gpu_check(_check_packed_masks_gpu, (interleave,), 600)

    @pytest.mark.parametrize("partial_fp16", [False, True])
    def test_reducer_bands_preserve_output_lse_and_pdl(self, partial_fp16):
        _run_gpu_check(_check_reducer_variants, (partial_fp16,), 240)

    @pytest.mark.parametrize("causal_mask", [True, False])
    @pytest.mark.parametrize("q_len", [1, 7, 8])
    def test_reducer_capacity_preserves_outputs(self, q_len, causal_mask):
        _run_gpu_check(
            _check_reducer_capacity_preserves_outputs, (q_len, causal_mask), 600
        )

    @pytest.mark.parametrize("page_size", [32, 64, 128])
    @pytest.mark.parametrize("heads,q_len", [(24, 4), (96, 8)])
    def test_sm107_kv_reuse_after_wrap(self, page_size, heads, q_len):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        # Both cluster sizes reuse slots across several turns of the K ring.
        # Include a partial page, a causal tail and uneven split lengths.
        case = _Case(4, 32769, heads, q_len, page_size=page_size)
        _run_gpu_check(
            _check_sm107_output_gpu,
            (case, True, True, 3, False, torch.float8_e4m3fn),
            300,
        )

    @pytest.mark.parametrize(
        "check",
        [
            _check_sm107_partial_scale_gpu,
            _check_sm107_mixed_schedules_gpu,
            _check_sm107_pair_tail_gpu,
        ],
    )
    def test_sm107_partial_results(self, check):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(check, (), 300)

    @pytest.mark.parametrize(
        "case",
        [
            _Case(1, 65536, 96, 8),
            _Case(1, 16384, 96, 4, page_size=128),
            _Case(1, 32768, 80, 8, page_size=32),
            # Multiple requests, a partial M tile and padded reduction lanes.
            _Case(2, 16385, 80, 4),
            _Case(5, 16897, 96, 4, page_size=32),
        ],
    )
    def test_sm107_short_pair_walks(self, case):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_output_gpu,
            (case, True, True, 1, None, torch.float8_e4m3fn),
            300,
        )

    def test_sm107_default_softmax_accuracy_and_cuda_graph(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_output_gpu,
            (_Case(64, 513, 96, 4), True, True, 1, None, torch.float8_e4m3fn),
            300,
        )

    @pytest.mark.parametrize(
        "case,causal_mask",
        [
            # Both groups reserve a complete, unmasked final tile.
            (_Case(64, 768, 96, 8), False),
            # Two masked tail tiles; the final tile has only one key.
            (_Case(64, 641, 96, 8), True),
            # An odd tile count makes group 0 perform the final sum merge.
            (_Case(64, 769, 96, 8), True),
            # Q > tile_N leaves multiple masked iterations in one group.
            (_Case(64, 769, 2, 257), True),
        ],
        ids=lambda value: value.name if isinstance(value, _Case) else None,
    )
    def test_sm107_fp32_softmax_group_final_tiles(self, case, causal_mask):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_output_gpu,
            (case, False, causal_mask, 1, False, torch.float8_e4m3fn),
            300,
        )

    @pytest.mark.parametrize("fp16_softmax", [True, False])
    @pytest.mark.parametrize(
        "case,variable_kv,causal_mask,min_split_kv",
        [
            # K < 128: every causal row ends inside the only tile.
            (_Case(1, 8, 128, 4), False, True, 1),
            (_Case(1, 8, 128, 4), False, False, 1),
            (_Case(2, 6, 64, 4), False, True, 1),
            # The last split holds only keys some causal rows cannot see.
            (_Case(1, 129, 128, 4), False, True, 2),
            (_Case(3, 258, 128, 4), True, True, 3),
            (_Case(4, 1000, 128, 2), True, True, 1),
            (_Case(16, 2048, 128, 4), False, True, 1),
            (_Case(2, 300, 128, 8), False, True, 1),
            (_Case(4, 1000, 128, 4), True, False, 2),
            # More work than 4-CTA clusters fit: 2-CTA fallback clusters run too.
            (_Case(64, 513, 128, 4), True, True, 1),
            (_Case(128, 4096, 128, 2), False, True, 1),
        ],
        ids=lambda value: value.name if isinstance(value, _Case) else None,
    )
    def test_sm107_fp8_out_accuracy_and_cuda_graph(
        self, case, variable_kv, causal_mask, min_split_kv, fp16_softmax
    ):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_output_gpu,
            (
                case,
                variable_kv,
                causal_mask,
                min_split_kv,
                fp16_softmax,
                torch.float8_e4m3fn,
            ),
            300,
        )

    @pytest.mark.parametrize("fp16_softmax", [True, False])
    @pytest.mark.parametrize(
        "case,variable_kv,causal_mask,min_split_kv",
        [
            # Long contexts use three M128 tiles, with a partial last tile at H80.
            (_Case(1, 65536, 96, 4), True, True, 1),
            (_Case(3, 16385, 80, 4), True, True, 3),
            # One M128 tile, including an odd head count.
            (_Case(2, 16385, 12, 4), True, False, 1),
            (_Case(2, 257, 1, 4), True, True, 1),
            # Short contexts retain the half-full second M256 tile.
            (_Case(2, 300, 96, 4), False, True, 1),
            (_Case(3, 1000, 96, 4), True, True, 3),
            (_Case(2, 300, 96, 4), False, False, 2),
            (_Case(2, 1000, 96, 8), True, True, 1),
            # Tokens that do not fill whole tiles at H=128.
            (_Case(2, 300, 128, 1), False, True, 1),
            (_Case(3, 258, 128, 3), True, True, 2),
            # Packing equals folding when tokens fill whole tiles.
            (_Case(2, 300, 128, 4), False, True, 1),
            # More work than 4-CTA clusters fit: 2-CTA fallback clusters run too.
            (_Case(64, 513, 96, 4), True, True, 1),
        ],
        ids=lambda value: value.name if isinstance(value, _Case) else None,
    )
    def test_sm107_fp8_out_packed_q(
        self, case, variable_kv, causal_mask, min_split_kv, fp16_softmax
    ):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_output_gpu,
            (
                case,
                variable_kv,
                causal_mask,
                min_split_kv,
                fp16_softmax,
                torch.float8_e4m3fn,
            ),
            300,
        )

    @pytest.mark.parametrize("fp16_softmax", [False, True])
    @pytest.mark.parametrize(
        "case,variable_kv,causal_mask,min_split_kv",
        [
            (_Case(1, 129, 96, 4), False, True, 2),
            (_Case(3, 385, 96, 8), True, True, 3),
            (_Case(64, 769, 96, 4), True, True, 1),
            (_Case(64, 768, 96, 8), False, False, 1),
        ],
        ids=lambda value: value.name if isinstance(value, _Case) else None,
    )
    def test_sm107_bf16_out_accuracy_and_cuda_graph(
        self, case, variable_kv, causal_mask, min_split_kv, fp16_softmax
    ):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_output_gpu,
            (
                case,
                variable_kv,
                causal_mask,
                min_split_kv,
                fp16_softmax,
                torch.bfloat16,
            ),
            300,
        )

    @pytest.mark.parametrize("output_dtype", [torch.float8_e4m3fn, torch.bfloat16])
    @pytest.mark.parametrize("fp16_softmax", [True, False])
    @pytest.mark.parametrize("min_split_kv", [1, 3])
    @pytest.mark.parametrize("heads", [128, 96, 12])
    def test_sm107_output_empty_rows(
        self, heads, min_split_kv, fp16_softmax, output_dtype
    ):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_output_empty_rows_gpu,
            (heads, min_split_kv, fp16_softmax, output_dtype, 300),
            300,
        )

    @pytest.mark.parametrize("fp16_softmax", [True, False])
    @pytest.mark.parametrize("min_split_kv", [1, 2])
    @pytest.mark.parametrize(
        "tile_scores", [(0.0, 2.0, 6.0, 8.0), (0.0, 4.0, 12.0, 16.0)]
    )
    def test_sm107_retained_max_on_last_tile(
        self, min_split_kv, fp16_softmax, tile_scores
    ):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        _run_gpu_check(
            _check_sm107_retained_max_gpu,
            (min_split_kv, fp16_softmax, tile_scores),
            300,
        )

    @pytest.mark.parametrize("kv_len,min_split_kv", [(8193, 64), (16385, 128)])
    def test_sm107_reducer_capacity(self, kv_len, min_split_kv):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            7,
        ):
            pytest.skip("Requires SM107")
        # Normalization leaves 33/65 nonempty splits, crossing reducer buckets.
        _run_gpu_check(
            _check_sm107_output_gpu,
            (
                _Case(2, kv_len, 96, 4),
                True,
                True,
                min_split_kv,
                True,
                torch.float8_e4m3fn,
            ),
            300,
        )
