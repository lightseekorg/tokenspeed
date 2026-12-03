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

from test.ci_system.minimax_amd_benchmark import (
    benchmark_row,
    cache_counters,
    cache_hit_percent,
    parse_concurrencies,
)

import pytest


def test_benchmark_subset_preserves_selected_points_and_order():
    assert parse_concurrencies("1,8") == (1, 8)
    assert parse_concurrencies("64,16,1") == (64, 16, 1)


@pytest.mark.parametrize("value", ["", "1,1", "0", "128", "8,", "one"])
def test_invalid_benchmark_selection_fails_before_workload(value):
    with pytest.raises(ValueError):
        parse_concurrencies(value)


def test_cache_delta_excludes_previous_work_and_sums_ranks():
    before = {"prompt": 100, "device_hit": 25, "host_hit": 0, "peer_hit": 0}
    exposition = "\n".join(
        [
            'tokenspeed:prefix_prompt_tokens_total{rank="0"} 550',
            'tokenspeed:prefix_prompt_tokens_total{rank="1"} 550',
            'tokenspeed:prefix_device_hit_tokens_total{rank="0"} 725',
            'tokenspeed:prefix_host_hit_tokens_total{rank="0"} 0',
            'tokenspeed:prefix_peer_hit_tokens_total{rank="0"} 0',
            'tokenspeed:prefix_prompt_tokens_created{rank="0"} 123456',
        ]
    )
    assert cache_hit_percent(before, cache_counters(exposition)) == 70


def test_missing_cache_reporting_is_not_reported_as_zero_hits():
    with pytest.raises(ValueError, match="Missing"):
        cache_counters("# no engine counters\n")


def test_hit_series_can_first_appear_after_cold_cache_admission():
    before = cache_counters('tokenspeed:prefix_prompt_tokens_total{rank="0"} 100')
    assert before == {"prompt": 100, "device_hit": 0, "host_hit": 0, "peer_hit": 0}
    after = cache_counters(
        'tokenspeed:prefix_prompt_tokens_total{rank="0"} 1100\n'
        'tokenspeed:prefix_device_hit_tokens_total{rank="0"} 700\n'
    )
    assert cache_hit_percent(before, after) == 70


@pytest.mark.parametrize("value", ["NaN", "+Inf", "-1"])
def test_present_but_invalid_hit_series_is_rejected(value):
    with pytest.raises(ValueError, match="invalid prefix host_hit"):
        cache_counters(
            'tokenspeed:prefix_prompt_tokens_total{rank="0"} 100\n'
            f'tokenspeed:prefix_host_hit_tokens_total{{rank="0"}} {value}\n'
        )


@pytest.mark.parametrize("prompt,hit", [(0, 0), (100, 101), (-1, 0)])
def test_invalid_cache_deltas_rejected(prompt, hit):
    before = {"prompt": 0, "device_hit": 0, "host_hit": 0, "peer_hit": 0}
    with pytest.raises(ValueError):
        cache_hit_percent(before, {**before, "prompt": prompt, "device_hit": hit})


@pytest.fixture
def client_summary():
    return {
        "Concurrency": 8,
        "Success Requests": 80,
        "Failed Requests": 0,
        "Avg Input Tokens": 8192,
        "Avg Output Tokens": 1024,
        "Test Duration (s)": 320,
        "Output Throughput (tok/s)": 256,
        "Avg TPOT (ms)": 25,
        "Avg TTFT (ms)": 150,
    }


@pytest.mark.parametrize("tp,expected_per_gpu", [(4, 64), (8, 32)])
def test_throughput_uses_duration_and_allocated_gpus(
    client_summary, tp, expected_per_gpu
):
    row = benchmark_row(client_summary, concurrency=8, cache_percent=68.75, tp=tp)
    assert row["input_tokens_per_second"] == 2048
    assert row["output_tokens_per_second_per_gpu"] == expected_per_gpu
    assert row["decode_tokens_per_second_per_user"] == 40
    assert row["prefix_cache_hit_percent"] == 68.75


@pytest.mark.parametrize(
    "key,value",
    [
        ("Success Requests", 0),
        ("Failed Requests", 1),
        ("Avg Input Tokens", 8193),
        ("Avg Output Tokens", 12),
        ("Concurrency", 1),
        ("Test Duration (s)", 200),
        ("Output Throughput (tok/s)", float("nan")),
    ],
)
def test_incomplete_or_wrong_workload_is_rejected(client_summary, key, value):
    with pytest.raises(ValueError):
        benchmark_row(
            {**client_summary, key: value}, concurrency=8, cache_percent=70, tp=8
        )


@pytest.mark.parametrize("tp", [0, 3, 16])
def test_unvalidated_parallelism_is_rejected(client_summary, tp):
    with pytest.raises(ValueError, match="TP4 and TP8"):
        benchmark_row(client_summary, concurrency=8, cache_percent=70, tp=tp)
