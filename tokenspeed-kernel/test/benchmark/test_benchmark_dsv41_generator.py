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

from typing import Any

import pytest
import tokenspeed_kernel.benchmark.generators.dsv41 as dsv41_generator
import torch
from tokenspeed_kernel.benchmark.harness import BenchmarkCaseError, BenchmarkRequest

_DSV41_CONFIG = {
    "model_profile": "dsv41_flash_tp4",
    "local_heads": 16,
    "swa_window": 128,
    "index_topk": 512,
    "index_heads": 32,
    "candidate_block_size": 8,
    "candidate_topk_blocks": 2048,
}


def _request(mode: str, parameters: dict[str, Any]) -> BenchmarkRequest:
    return BenchmarkRequest(
        family="attention",
        mode=mode,
        parameters={**_DSV41_CONFIG, **parameters},
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )


def test_spread_rows_selects_distinct_sorted_visible_rows() -> None:
    rows, lens = dsv41_generator.spread_rows(torch.tensor([0, 3, 512, 5000]), 512)

    assert lens.tolist() == [0, 3, 512, 512]
    assert (rows[0] == -1).all()
    assert rows[1, :4].tolist() == [0, 1, 2, -1]
    assert rows[2].tolist() == list(range(512))
    long_history = rows[3]
    assert (long_history[1:] > long_history[:-1]).all()
    assert 0 <= long_history.min() and long_history.max() < 5000


def test_prefill_swa_indices_address_retained_prefix_and_chunk() -> None:
    # Prefix 200 retains positions 73..199; the chunk starts at row 127.
    indices = dsv41_generator.prefill_swa_indices(
        torch.tensor([200, 201]), prefix_begin=73, swa_window=128
    )

    assert indices[0].tolist() == list(range(0, 128))
    assert indices[1].tolist() == list(range(1, 129))


def test_prefill_swa_indices_cold_chunk_masks_missing_history() -> None:
    indices = dsv41_generator.prefill_swa_indices(
        torch.tensor([0, 2]), prefix_begin=0, swa_window=4
    )

    assert indices.tolist() == [[-1, -1, -1, 0], [-1, 0, 1, 2]]


def test_prefill_batch_layout_orders_histories_then_swa_keys() -> None:
    # Request 0: prefix 200 (retains 73..199) + 2 tokens; request 1: cold, 3
    # tokens. Ratio 2: histories of 101 and 1 rows, then 129 and 3 SWA rows.
    layout = dsv41_generator.prefill_batch_layout([(200, 2), (0, 3)], 128, 512, 2)

    assert layout["history_rows"] == [101, 1]
    assert layout["swa_rows"] == [129, 3]
    assert layout["workspace_history_rows"] == 102
    assert layout["workspace_rows"] == 102 + 132
    assert layout["positions"].tolist() == [200, 201, 0, 1, 2]
    indices = layout["indices"]
    assert indices.dtype == torch.int32 and indices.shape == (5, 640)
    # windows: request 0 from row 102, request 1 from row 102 + 129
    assert indices[0, :128].tolist() == list(range(102, 230))
    assert indices[1, :128].tolist() == list(range(103, 231))
    assert indices[2, :128].tolist() == [-1] * 127 + [231]
    assert indices[4, 125:128].tolist() == [231, 232, 233]
    # selections: (position + 1) // 2 visible history rows, shifted per request
    assert indices[0, 128:228].tolist() == list(range(100))
    assert indices[0, 228:].tolist() == [-1] * 412
    assert indices[2, 128:].tolist() == [-1] * 512
    assert indices[3, 128:130].tolist() == [101, -1]
    shared = dsv41_generator.prefill_batch_layout(
        [(200, 2), (0, 3)], 128, 512, 2, selection="shared"
    )
    # every query of a request takes its first query's selection
    assert torch.equal(shared["indices"][:, :128], indices[:, :128])
    assert torch.equal(shared["indices"][1, 128:], indices[0, 128:])
    assert shared["indices"][4, 128:].tolist() == [-1] * 512
    with pytest.raises(ValueError, match="selection"):
        dsv41_generator.prefill_batch_layout([(5, 2)], 128, 512, 2, selection="x")
    swa_only = dsv41_generator.prefill_batch_layout([(5, 2)], 128, 512, 0)
    assert swa_only["indices"].shape == (2, 128)
    assert swa_only["workspace_history_rows"] == 0


@pytest.mark.parametrize("ratio", [1, 2])
def test_prefill_spread_selections_do_not_repeat_between_neighbours(ratio) -> None:
    # A 2048-token chunk on a 100000-token prefix: every query's history is
    # 100 to 200 times the 512 selected rows, and at ratio 2 neighbours often
    # see the same history.
    layout = dsv41_generator.prefill_batch_layout([(100000, 2048)], 128, 512, ratio)
    selected = layout["indices"][:, 128:].long()
    visible = (layout["positions"] + 1) // ratio

    assert (selected[:, 1:] > selected[:, :-1]).all()
    assert (selected[:, 0] >= 0).all() and (selected[:, -1] < visible).all()
    for t in range(selected.shape[0] - 1):
        shared = set(selected[t].tolist()) & set(selected[t + 1].tolist())
        assert len(shared) <= 5, (t, len(shared))


def test_parse_prefill_requests_reads_pairs_and_refuses_others() -> None:
    assert dsv41_generator.parse_prefill_requests("100000:2048,0:5") == [
        (100000, 2048),
        (0, 5),
    ]
    for bad in ("", "1", "1:0", "-1:4", "a:b", 7):
        with pytest.raises(BenchmarkCaseError):
            dsv41_generator.parse_prefill_requests(bad)


def test_dep8_prefill_suite_loads_served_steps() -> None:
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite

    suite = load_suite(
        Path(__file__).parents[2]
        / "benchmarks"
        / "amd"
        / "gfx950-dsv41-dep8-prefill.json"
    )
    assert len(suite.cases) == 42
    for case in suite.cases:
        pairs = dsv41_generator.parse_prefill_requests(
            case.request.parameters["requests"]
        )
        tokens = sum(t for _, t in pairs)
        step = case.id.split("/")[1].split("-")[0]
        assert tokens == {"s2k": 2048, "s8k": 8192, "s32k": 32768}[step]
        assert all(t <= 8192 for _, t in pairs)


def test_dsv41_dense_prefill_fp8_needs_requests() -> None:
    request = _request(
        "dsv41_dense_prefill",
        {"prefix_tokens": 0, "tokens": 8, "compress_ratio": 2, "kv_dtype": "fp8"},
    )
    with pytest.raises(BenchmarkCaseError, match="kv_dtype fp8 needs requests"):
        dsv41_generator.prepare_dsv41_dense_prefill(request, None)


@pytest.mark.parametrize(
    ("mode", "prepare", "parameters", "expected_traits"),
    [
        (
            "dsv41_index_topk",
            dsv41_generator.prepare_dsv41_index_topk,
            {
                "batch": 1,
                "q_len_per_req": 6,
                "context_length": 8192,
                "compress_ratio": 2,
                "selection": "full",
                "table_pages": 64,
                "query_chunk_size": 256,
            },
            {
                "index_heads": 32,
                "index_k_format": "mxfp4",
                "index_shards": 1,
                "native_indexer": False,
            },
        ),
        (
            "dsv41_dense_prefill",
            dsv41_generator.prepare_dsv41_dense_prefill,
            {"prefix_tokens": 0, "tokens": 64, "compress_ratio": 1},
            {"num_q_heads": 16, "selected_width": 640, "sinks": True},
        ),
        (
            "dsv41_dense_prefill",
            dsv41_generator.prepare_dsv41_dense_prefill,
            {"prefix_tokens": 0, "tokens": 64, "compress_ratio": 0},
            {"selected_width": 128},
        ),
    ],
)
def test_dsv41_generator_selection_traits_match_operation_api(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    prepare: Any,
    parameters: dict[str, object],
    expected_traits: dict[str, object],
) -> None:
    captured: dict[str, object] = {}

    def capture_selection(_request, _platform, selected_mode, _roles, traits):
        captured["mode"] = selected_mode
        captured.update(traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(dsv41_generator, "_select", capture_selection)

    with pytest.raises(RuntimeError, match="selection captured"):
        prepare(_request(mode, parameters), None)

    assert captured["mode"] == mode
    assert expected_traits.items() <= captured.items()


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"compress_ratio": 0}, "compress their history"),
        ({"table_pages": 63}, "table_pages must cover"),
        ({"selection": "unknown"}, "Implemented DSV4.1 selection"),
    ],
)
def test_dsv41_index_topk_rejects_inconsistent_cases(
    parameters: dict[str, object], message: str
) -> None:
    request = _request(
        "dsv41_index_topk",
        {
            "batch": 1,
            "q_len_per_req": 6,
            "context_length": 8192,
            "compress_ratio": 2,
            "selection": "full",
            "table_pages": 64,
            "query_chunk_size": 256,
            **parameters,
        },
    )

    with pytest.raises(BenchmarkCaseError, match=message):
        dsv41_generator.prepare_dsv41_index_topk(request, None)


def test_dsv41_generator_rejects_unimplemented_model_profile() -> None:
    request = _request(
        "dsv41_dense_prefill",
        {
            "model_profile": "unknown",
            "prefix_tokens": 0,
            "tokens": 64,
            "compress_ratio": 1,
        },
    )

    with pytest.raises(BenchmarkCaseError, match="model_profile"):
        dsv41_generator.prepare_dsv41_dense_prefill(request, None)
