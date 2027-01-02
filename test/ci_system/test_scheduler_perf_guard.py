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

import json

import pytest
import scheduler_perf_guard as guard

ANNOTATE_OUTPUT = """\
--------------------------------------------------------------------------------
Ir                      file:function
--------------------------------------------------------------------------------
825,617,708 (100.0%)  ???:main [/bench]
  285,005,619 (34.52%)  ???:tokenspeed::CacheCoordinator::Admit(tokenspeed::CacheCoordinator::PrefixProbe&&) [/bench]
    1,945,340 ( 0.24%)  ???:std::deque<X>::emplace_back<tokenspeed::CacheCoordinator::Admit(int)::{lambda()#1}> [/bench]
       12,000 ( 0.00%)  /src/cache_admission.cpp:tokenspeed::CacheCoordinator::AdmitLater() [/bench]
"""


def test_reads_callgrind_totals():
    assert (
        guard.parse_callgrind_totals("events: Ir\nsummary: 1234\ntotals: 1234\n")
        == 1234
    )
    with pytest.raises(guard.GuardError):
        guard.parse_callgrind_totals("events: Ir\n")


def test_inclusive_cost_counts_only_the_function_itself():
    assert (
        guard.parse_inclusive_cost(ANNOTATE_OUTPUT, guard.ADMIT_FUNCTION) == 285_005_619
    )
    with pytest.raises(guard.GuardError):
        guard.parse_inclusive_cost(ANNOTATE_OUTPUT, "tokenspeed::Scheduler::Advance(")


def test_per_sample_cost_cancels_setup():
    # 1000 instructions of setup, 50 per sample.
    assert guard.per_sample(1000 + 10 * 50, 1000 + 40 * 50, 10, 40) == 50
    with pytest.raises(guard.GuardError):
        guard.per_sample(1, 2, 3, 3)
    with pytest.raises(guard.GuardError):
        guard.per_sample(100, 100, 1, 11)


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (102.5, "regression"),
        (101.5, "within_budget"),
        (98.5, "within_budget"),
        (97.0, "improvement"),
    ],
)
def test_instruction_budget(candidate, expected):
    assert guard.classify_instructions(100.0, candidate)[0] == expected


def _results(
    scale_admit: float,
    decode_admit_64k: float,
    host_pinned_16k: float = 100.0,
    host_query_16k: float = 200.0,
    host_pinned_g1: float = 30.0,
    host_mutate_16k: float = 1050.0,
    waiting_1024_admit: float = 100.0,
    waiting_1024_api: float = 1200.0,
    waiting_short_prefill_yield_32k_step: float = 205.0,
    aged_512_admit: float = 105.0,
    hit_reacquire_64k_admit: float = 105.0,
    hit_reacquire_64k_step: float = 205.0,
    all_pinned_reject_4k_admit: float = 102.0,
    all_pinned_wt_16k_admit: float = 102.0,
    gds_recovery_512_plan: float = 310.0,
    gds_intervals_wb_256_plan: float = 105.0,
    gds_intervals_wt_256_plan: float = 105.0,
    hybrid_gds_partial_512_step: float = 205.0,
    hybrid_chain_eviction_lru_150k_admit: float = 115.0,
    hybrid_host_segments_lru_2048_acquire: float = 110.0,
    hybrid_host_segments_aged_tail_first_1024_acquire: float = 110.0,
    forward_batch_16k_build: float = 102.0,
    block_pool_6144_acquire: float = 110.0,
    block_pool_6144_release: float = 110.0,
    group_allocator_16k_step: float = 202.0,
) -> dict[str, dict[str, float]]:
    results = {}
    for case in guard.INSTRUCTION_CASES:
        results[case.name] = {
            metric: (
                1000.0
                if metric in ("api", "mutate")
                else (200.0 if metric in ("query", "step") else 100.0)
            )
            for metric, _ in case.metrics
        }
    results["full_cache_1m_hit0"]["api"] = 1000.0 * scale_admit
    results["decode_64k"]["admit"] = decode_admit_64k
    results["host_stats_query_16k"]["pinned"] = host_pinned_16k
    results["host_stats_query_16k"]["query"] = host_query_16k
    results["host_stats_query_4k_g1"]["pinned"] = host_pinned_g1
    results["host_stats_mutations_16k"]["mutate"] = host_mutate_16k
    results["waiting_full_slots_1024"]["admit"] = waiting_1024_admit
    results["waiting_full_slots_1024"]["api"] = waiting_1024_api
    results["waiting_short_prefill_yield_32k"][
        "step"
    ] = waiting_short_prefill_yield_32k_step
    results["aged_cache_512_dspark"]["admit"] = aged_512_admit
    results["hit_reacquire_64k"]["admit"] = hit_reacquire_64k_admit
    results["hit_reacquire_64k"]["step"] = hit_reacquire_64k_step
    results["all_pinned_reject_4k"]["admit"] = all_pinned_reject_4k_admit
    results["all_pinned_wt_16k"]["admit"] = all_pinned_wt_16k_admit
    results["gds_recovery_512"]["plan"] = gds_recovery_512_plan
    results["gds_intervals_wb_256"]["plan"] = gds_intervals_wb_256_plan
    results["gds_intervals_wt_256"]["plan"] = gds_intervals_wt_256_plan
    results["hybrid_gds_partial_512"]["step"] = hybrid_gds_partial_512_step
    results["hybrid_chain_eviction_lru_150k"][
        "admit"
    ] = hybrid_chain_eviction_lru_150k_admit
    results["hybrid_host_segments_lru_2048"][
        "acquire"
    ] = hybrid_host_segments_lru_2048_acquire
    results["hybrid_host_segments_aged_tail_first_1024"][
        "acquire"
    ] = hybrid_host_segments_aged_tail_first_1024_acquire
    results["forward_batch_16k"]["build"] = forward_batch_16k_build
    results["block_pool_frag_6144"]["acquire"] = block_pool_6144_acquire
    results["block_pool_frag_6144"]["release"] = block_pool_6144_release
    results["group_allocator_16k"]["step"] = group_allocator_16k_step
    return results


def _status(report, check):
    return next(item["status"] for item in report["scaling"] if item["check"] == check)


def test_scaling_checks_block_new_growth_only():
    # Decode admission growing with context blocks when the base did not grow.
    report = guard.instruction_report(_results(1.0, 100.0), _results(1.0, 224.0))
    assert report["status"] == "regression"
    assert _status(report, "decode_admit_vs_context") == "regression"
    # Growth the base already had is reported without blocking...
    report = guard.instruction_report(_results(1.0, 224.0), _results(1.0, 224.0))
    assert _status(report, "decode_admit_vs_context") == "preexisting"
    assert report["status"] == "passed"
    # ...and fixing it passes.
    report = guard.instruction_report(_results(1.0, 224.0), _results(1.0, 100.5))
    assert _status(report, "decode_admit_vs_context") == "passed"
    assert _status(report, "admission_vs_cache_size") == "passed"


def test_a_base_without_a_benchmark_bootstraps_its_cases():
    base = _results(1.0, 100.0)
    for name in ("decode_8k", "decode_64k"):
        del base[name]
    report = guard.instruction_report(base, _results(1.0, 100.0))
    assert report["status"] == "bootstrap"
    decode = [
        item for item in report["comparisons"] if item["case"].startswith("decode")
    ]
    assert {item["classification"] for item in decode} == {"bootstrap"}
    assert _status(report, "decode_admit_vs_context") == "passed"
    # A candidate regression still blocks while other cases bootstrap.
    report = guard.instruction_report(base, _results(1.0, 200.0))
    assert report["status"] == "regression"
    assert "within_budget" in guard.render_instructions(report)


def test_host_stats_scaling_checks_block_on_bootstrap_and_catch_write_shift():
    # Even on a bootstrap run (base predates host_stats), a full-table scan or
    # a write-side scan in the candidate must fail immediately.
    base = _results(1.0, 100.0)
    for case in guard.INSTRUCTION_CASES:
        if case.binary == guard.HOST_STATS:
            del base[case.name]

    ok = guard.instruction_report(base, _results(1.0, 100.0))
    assert ok["status"] == "bootstrap"
    assert _status(ok, "host_pinned_query_vs_entries") == "passed"
    assert _status(ok, "host_summary_query_vs_entries") == "passed"
    assert _status(ok, "host_pinned_query_vs_groups") == "passed"
    assert _status(ok, "host_mutations_vs_entries") == "passed"

    query_scan = guard.instruction_report(
        base, _results(1.0, 100.0, host_pinned_16k=390.0, host_query_16k=490.0)
    )
    assert query_scan["status"] == "regression"
    assert _status(query_scan, "host_pinned_query_vs_entries") == "regression"
    assert _status(query_scan, "host_summary_query_vs_entries") == "regression"

    write_scan = guard.instruction_report(
        base, _results(1.0, 100.0, host_mutate_16k=3800.0)
    )
    assert write_scan["status"] == "regression"
    assert _status(write_scan, "host_mutations_vs_entries") == "regression"

    group_blowup = guard.instruction_report(
        base, _results(1.0, 100.0, host_pinned_g1=10.0)
    )
    assert group_blowup["status"] == "regression"
    assert _status(group_blowup, "host_pinned_query_vs_groups") == "regression"


def test_waiting_queue_and_aged_cache_scaling_checks_block_on_bootstrap():
    base = _results(1.0, 100.0)
    for case in guard.INSTRUCTION_CASES:
        if case.binary in (guard.WAITING_QUEUE, guard.AGED_CACHE):
            del base[case.name]

    ok = guard.instruction_report(base, _results(1.0, 100.0))
    assert ok["status"] == "bootstrap"
    assert _status(ok, "waiting_queue_full_slots_admit") == "passed"
    assert _status(ok, "waiting_queue_full_slots_api") == "passed"
    assert _status(ok, "aged_cache_admit_vs_parents") == "passed"

    waiting_admit_scan = guard.instruction_report(
        base, _results(1.0, 100.0, waiting_1024_admit=390.0)
    )
    assert waiting_admit_scan["status"] == "regression"
    assert _status(waiting_admit_scan, "waiting_queue_full_slots_admit") == "regression"

    waiting_quadratic = guard.instruction_report(
        base, _results(1.0, 100.0, waiting_1024_api=9000.0)
    )
    assert waiting_quadratic["status"] == "regression"
    assert _status(waiting_quadratic, "waiting_queue_full_slots_api") == "regression"

    aged_scan = guard.instruction_report(
        base, _results(1.0, 100.0, aged_512_admit=350.0)
    )
    assert aged_scan["status"] == "regression"
    assert _status(aged_scan, "aged_cache_admit_vs_parents") == "regression"


def test_hit_and_pinned_scaling_checks_block_on_bootstrap():
    base = _results(1.0, 100.0)
    for case in guard.INSTRUCTION_CASES:
        if case.binary == guard.HIT_AND_PINNED:
            del base[case.name]

    ok = guard.instruction_report(base, _results(1.0, 100.0))
    assert ok["status"] == "bootstrap"
    assert _status(ok, "hit_reacquire_vs_cache_size") == "passed"
    assert _status(ok, "hit_reacquire_step_vs_cache_size") == "passed"
    assert _status(ok, "all_pinned_reject_vs_entries") == "passed"
    assert _status(ok, "all_pinned_wt_reject_vs_entries") == "passed"

    hit_scan = guard.instruction_report(
        base, _results(1.0, 100.0, hit_reacquire_64k_admit=300.0)
    )
    assert hit_scan["status"] == "regression"
    assert _status(hit_scan, "hit_reacquire_vs_cache_size") == "regression"

    hit_step_scan = guard.instruction_report(
        base, _results(1.0, 100.0, hit_reacquire_64k_step=400.0)
    )
    assert hit_step_scan["status"] == "regression"
    assert _status(hit_step_scan, "hit_reacquire_step_vs_cache_size") == "regression"
    assert _status(hit_step_scan, "hit_reacquire_vs_cache_size") == "passed"

    pinned_scan = guard.instruction_report(
        base, _results(1.0, 100.0, all_pinned_reject_4k_admit=390.0)
    )
    assert pinned_scan["status"] == "regression"
    assert _status(pinned_scan, "all_pinned_reject_vs_entries") == "regression"
    assert _status(pinned_scan, "all_pinned_wt_reject_vs_entries") == "passed"

    wt_pinned_scan = guard.instruction_report(
        base, _results(1.0, 100.0, all_pinned_wt_16k_admit=390.0)
    )
    assert wt_pinned_scan["status"] == "regression"
    assert _status(wt_pinned_scan, "all_pinned_wt_reject_vs_entries") == "regression"
    assert _status(wt_pinned_scan, "all_pinned_reject_vs_entries") == "passed"


def test_newly_wired_benchmark_scaling_checks_block_on_bootstrap():
    new_binaries = {
        guard.GDS_RECOVERY,
        guard.GDS_INTERVALS,
        guard.HYBRID_POLICY,
        guard.HYBRID_CHAIN_EVICTION,
        guard.HYBRID_HOST_SEGMENTS,
        guard.FORWARD_BATCH,
        guard.BLOCK_POOL,
        guard.GROUP_ALLOCATOR,
    }
    base = _results(1.0, 100.0)
    for case in guard.INSTRUCTION_CASES:
        if case.binary in new_binaries:
            del base[case.name]

    ok = guard.instruction_report(base, _results(1.0, 100.0))
    assert ok["status"] == "bootstrap"
    for check_name in (
        "gds_recovery_vs_chain_depth",
        "gds_intervals_wb_vs_checkpoints",
        "gds_intervals_wt_vs_checkpoints",
        "hybrid_gds_partial_vs_checkpoints",
        "hybrid_chain_eviction_lru_vs_depth",
        "hybrid_host_segments_lru_vs_sessions",
        "hybrid_host_segments_aged_tail_first_vs_sessions",
        "forward_batch_vs_released_prefix",
        "block_pool_acquire_vs_parents",
        "block_pool_release_vs_parents",
        "group_allocator_vs_logical_slots",
    ):
        assert _status(ok, check_name) == "passed"

    regressions = [
        ("gds_recovery_vs_chain_depth", {"gds_recovery_512_plan": 900.0}),
        ("gds_intervals_wb_vs_checkpoints", {"gds_intervals_wb_256_plan": 350.0}),
        ("gds_intervals_wt_vs_checkpoints", {"gds_intervals_wt_256_plan": 350.0}),
        ("hybrid_gds_partial_vs_checkpoints", {"hybrid_gds_partial_512_step": 350.0}),
        (
            "hybrid_chain_eviction_lru_vs_depth",
            {"hybrid_chain_eviction_lru_150k_admit": 450.0},
        ),
        (
            "hybrid_host_segments_lru_vs_sessions",
            {"hybrid_host_segments_lru_2048_acquire": 450.0},
        ),
        (
            "hybrid_host_segments_aged_tail_first_vs_sessions",
            {"hybrid_host_segments_aged_tail_first_1024_acquire": 450.0},
        ),
        ("forward_batch_vs_released_prefix", {"forward_batch_16k_build": 350.0}),
        ("block_pool_acquire_vs_parents", {"block_pool_6144_acquire": 350.0}),
        ("block_pool_release_vs_parents", {"block_pool_6144_release": 350.0}),
        ("group_allocator_vs_logical_slots", {"group_allocator_16k_step": 350.0}),
    ]
    for check_name, kwargs in regressions:
        report = guard.instruction_report(base, _results(1.0, 100.0, **kwargs))
        assert report["status"] == "regression"
        assert _status(report, check_name) == "regression"


def test_instruction_case_commands_place_samples_in_cli_positions(tmp_path):
    cases_by_name = {case.name: case for case in guard.INSTRUCTION_CASES}
    assert cases_by_name["gds_recovery_128"].command(tmp_path, 12) == [
        str(tmp_path / guard.GDS_RECOVERY),
        "128",
        "12",
        "4",
    ]
    assert cases_by_name["gds_intervals_wb_64"].command(tmp_path, 12) == [
        str(tmp_path / guard.GDS_INTERVALS),
        "64",
        "4",
        "4",
        "write_back",
        "12",
    ]
    assert cases_by_name["hybrid_gds_partial_128"].command(tmp_path, 12) == [
        str(tmp_path / guard.HYBRID_POLICY),
        "gds",
        "partial",
        "128",
        "12",
        "4",
    ]
    assert cases_by_name["hybrid_chain_eviction_lru_15k"].command(tmp_path, 6) == [
        str(tmp_path / guard.HYBRID_CHAIN_EVICTION),
        "hybrid_lru",
        "240",
        "200",
        "0",
        "6",
    ]
    assert cases_by_name["hybrid_host_segments_lru_256"].command(tmp_path, 12) == [
        str(tmp_path / guard.HYBRID_HOST_SEGMENTS),
        "lru",
        "256",
        "4",
        "1",
        "0",
        "12",
    ]
    assert cases_by_name["forward_batch_4k"].command(tmp_path, 12) == [
        str(tmp_path / guard.FORWARD_BATCH),
        "64",
        "4096",
        "12",
    ]
    assert cases_by_name["block_pool_frag_1536"].command(tmp_path, 3) == [
        str(tmp_path / guard.BLOCK_POOL),
        "1536",
        "1152",
        "3",
    ]
    assert cases_by_name["group_allocator_4k"].command(tmp_path, 25) == [
        str(tmp_path / guard.GROUP_ALLOCATOR),
        "32",
        "4096",
        "1",
        "4",
        "25",
    ]


def test_timing_uses_the_median_round():
    # One slow round does not decide; two of three do.
    assert (
        guard.classify_timing([(0.30, 3.0), (0.01, 0.1), (0.00, 0.0)])[0]
        == "within_budget"
    )
    assert (
        guard.classify_timing([(0.30, 3.0), (0.20, 2.0), (0.00, 0.0)])[0]
        == "regression"
    )
    # A large relative change of a tiny time stays within budget.
    assert (
        guard.classify_timing([(0.50, 0.01), (0.50, 0.01), (0.50, 0.01)])[0]
        == "within_budget"
    )
    # Rounds on opposite sides of the budget void the verdict.
    assert (
        guard.classify_timing([(0.30, 3.0), (-0.20, -2.0), (0.10, 1.0)])[0]
        == "inconclusive"
    )
    assert (
        guard.classify_timing([(-0.10, -1.0), (-0.20, -2.0), (0.00, 0.0)])[0]
        == "improvement"
    )


def test_round_change_compares_medians():
    change, delta = guard.round_change([1.0, 2.0, 100.0], [2.0, 4.0, 4.0])
    assert change == pytest.approx(1.0)
    assert delta == pytest.approx(2.0)


def test_missing_required_symbols_parses_defined_code_symbols_only():
    nm_output = "\n".join(
        [
            "00000000000f6c70 T tokenspeed::Scheduler::SubmitRequests(std::vector<int> const&)",
            "00000000000afc70 W tokenspeed::benchmark::AgedCacheWorkload::RunAdmitStep(int)",
            "00000000000376cc t tokenspeed::Scheduler::Advance(int) (.cold)",
            "000000000053ed20 d tokenspeed::benchmark::HostStatsWorkload::RunQueryStep(int)",
            "                 U tokenspeed::Scheduler::NextExecutionPlan(int)",
        ]
    )
    symbols = guard.parse_defined_code_symbols(nm_output)
    assert (
        guard.missing_required_symbols(
            symbols,
            (
                "tokenspeed::Scheduler::SubmitRequests(",
                "tokenspeed::benchmark::AgedCacheWorkload::RunAdmitStep(",
                "tokenspeed::Scheduler::Advance(",
            ),
        )
        == []
    )
    assert guard.missing_required_symbols(
        symbols,
        (
            "tokenspeed::benchmark::HostStatsWorkload::RunQueryStep(",
            "tokenspeed::Scheduler::NextExecutionPlan(",
        ),
    ) == [
        "tokenspeed::benchmark::HostStatsWorkload::RunQueryStep(",
        "tokenspeed::Scheduler::NextExecutionPlan(",
    ]


def _write_executable(path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def test_run_instructions_bootstraps_incompatible_base_but_requires_candidate_symbols(
    tmp_path,
):
    candidate_dir = tmp_path / "candidate"
    base_dir = tmp_path / "base"
    candidate_dir.mkdir()
    base_dir.mkdir()

    all_binaries = {case.binary for case in guard.INSTRUCTION_CASES}
    for binary in all_binaries:
        (candidate_dir / binary).write_text("candidate\n", encoding="utf-8")
        (base_dir / binary).write_text("base\n", encoding="utf-8")

    nm_script = tmp_path / "fake-nm"
    _write_executable(
        nm_script,
        """#!/bin/sh
set -eu
for arg do bin="$arg"; done
name="${bin##*/}"
dir="${bin%/*}"
side="${dir##*/}"
echo "0000000000001000 T tokenspeed::Scheduler::SubmitRequests(int)"
echo "0000000000001010 T tokenspeed::Scheduler::NextExecutionPlan(int)"
echo "0000000000001020 T tokenspeed::Scheduler::Advance(int)"
echo "0000000000001030 T tokenspeed::CacheCoordinator::Admit(int)"
if [ "$name" = "tokenspeed_scheduler_host_stats_benchmark" ]; then
  echo "0000000000002000 W tokenspeed::benchmark::HostStatsWorkload::RunQueryStep(int)"
  echo "0000000000002010 W tokenspeed::benchmark::HostStatsWorkload::RunMutationStep(int)"
  echo "0000000000002020 T tokenspeed::HostCache::CacheHostBlock(int)"
  if [ "$side" = "candidate" ]; then
    echo "0000000000002030 T tokenspeed::HostCache::NumPinnedHostCachedBlocks() const"
  fi
fi
if [ "$name" = "tokenspeed_scheduler_aged_cache_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "0000000000003000 W tokenspeed::benchmark::AgedCacheWorkload::RunAdmitStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_hit_and_pinned_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "0000000000004000 W tokenspeed::benchmark::HitAndPinnedWorkload::RunHitReacquireStep(unsigned long)"
  echo "0000000000004010 W tokenspeed::benchmark::HitAndPinnedWorkload::RunAllPinnedRejectStep()"
  echo "0000000000004020 W tokenspeed::benchmark::HitAndPinnedWorkload::RunAllPinnedWriteThroughRejectStep()"
fi
if [ "$name" = "tokenspeed_scheduler_gds_benchmark" ]; then
  echo "0000000000005000 T tokenspeed::PlanGdsEviction(int)"
fi
if [ "$name" = "tokenspeed_scheduler_gds_intervals_benchmark" ]; then
  echo "0000000000005010 T tokenspeed::PlanTieredDeviceEviction(int)"
  if [ "$side" = "candidate" ]; then
    echo "0000000000005020 T tokenspeed::benchmark::RunGdsIntervalsStep(int)"
  fi
fi
if [ "$name" = "tokenspeed_scheduler_hybrid_policy_benchmark" ]; then
  echo "0000000000005030 T tokenspeed::PlanGdsEviction(int)"
  if [ "$side" = "candidate" ]; then
    echo "0000000000005040 T tokenspeed::benchmark::RunHybridPolicyStep(int)"
  fi
fi
if [ "$name" = "tokenspeed_scheduler_hybrid_chain_eviction_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "0000000000005048 T tokenspeed::benchmark::RunHybridChainEvictionStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_hybrid_host_segments_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "000000000000504c T tokenspeed::benchmark::RunHybridHostSegmentsStep(int)"
  echo "000000000000504e T tokenspeed::HostCache::AcquireHostSegments(int)"
fi
if [ "$name" = "tokenspeed_scheduler_forward_batch_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "0000000000005050 T tokenspeed::benchmark::BuildForwardBatchStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_block_pool_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "0000000000005060 T tokenspeed::benchmark::RunBlockPoolAcquireStep(int)"
  echo "0000000000005070 T tokenspeed::benchmark::RunBlockPoolReleaseStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_group_allocator_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "0000000000005080 T tokenspeed::benchmark::RunGroupAllocatorStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_waiting_queue_benchmark" ] && [ "$side" = "candidate" ]; then
  echo "0000000000005090 W tokenspeed::benchmark::WaitingQueueWorkload::RunShortPrefillYieldStep()"
fi
""",
    )

    valgrind_script = tmp_path / "fake-valgrind"
    _write_executable(
        valgrind_script,
        """#!/bin/sh
set -eu
out=""
for arg do
  case "$arg" in
    --callgrind-out-file=*) out="${arg#--callgrind-out-file=}" ;;
  esac
done
stem="${out##*/}"
stem="${stem%.callgrind}"
samples="${stem##*-}"
total=$((1000 + samples * 100))
printf 'events: Ir\\nsummary: %d\\ntotals: %d\\n' "$total" "$total" > "$out"
""",
    )

    annotate_script = tmp_path / "fake-annotate"
    _write_executable(
        annotate_script,
        """#!/bin/sh
set -eu
for arg do callgrind_file="$arg"; done
stem="${callgrind_file##*/}"
stem="${stem%.callgrind}"
samples="${stem##*-}"
cost=$((500 + samples * 50))
printf '  %d (50.00%%)  ???:tokenspeed::CacheCoordinator::Admit(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::HostCache::NumPinnedHostCachedBlocks() [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::HostCache::CacheHostBlock(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::HostCache::AcquireHostSegments(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::PlanGdsEviction(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::PlanTieredDeviceEviction(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::benchmark::RunBlockPoolAcquireStep(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::benchmark::RunBlockPoolReleaseStep(int) [/bench]\\n' "$cost"
""",
    )

    out_dir = tmp_path / "out"
    exit_code = guard.main(
        [
            "instructions",
            "--candidate",
            str(candidate_dir),
            "--base",
            str(base_dir),
            "--output",
            str(out_dir),
            "--valgrind",
            str(valgrind_script),
            "--callgrind-annotate",
            str(annotate_script),
            "--nm",
            str(nm_script),
        ]
    )
    assert exit_code == 0
    report = json.loads((out_dir / "instructions.json").read_text(encoding="utf-8"))
    assert report["status"] == "bootstrap"
    # Base missing toggle wrapper (aged_cache) or metric symbol (host_stats_query) bootstraps.
    aged_comparisons = [
        item for item in report["comparisons"] if item["case"].startswith("aged_cache_")
    ]
    assert {item["classification"] for item in aged_comparisons} == {"bootstrap"}
    host_query_comparisons = [
        item
        for item in report["comparisons"]
        if item["case"].startswith("host_stats_query_")
    ]
    assert {item["classification"] for item in host_query_comparisons} == {"bootstrap"}
    host_mut_comparisons = [
        item
        for item in report["comparisons"]
        if item["case"].startswith("host_stats_mutations_")
    ]
    assert {item["classification"] for item in host_mut_comparisons} == {
        "within_budget"
    }
    full_comparisons = [
        item for item in report["comparisons"] if item["case"].startswith("full_cache_")
    ]
    assert {item["classification"] for item in full_comparisons} == {"within_budget"}
    gds_recovery_comparisons = [
        item
        for item in report["comparisons"]
        if item["case"].startswith("gds_recovery_")
    ]
    assert {item["classification"] for item in gds_recovery_comparisons} == {
        "within_budget"
    }
    for prefix in (
        "gds_intervals_",
        "hybrid_gds_",
        "hybrid_chain_eviction_",
        "hybrid_host_segments_",
        "forward_batch_",
        "block_pool_",
        "group_allocator_",
        "waiting_short_prefill_yield_",
    ):
        bootstrapped = [
            item for item in report["comparisons"] if item["case"].startswith(prefix)
        ]
        assert {item["classification"] for item in bootstrapped} == {"bootstrap"}
    assert _status(report, "aged_cache_admit_vs_parents") == "passed"
    hit_and_pinned_comparisons = [
        item
        for item in report["comparisons"]
        if item["case"].startswith(("hit_reacquire_", "all_pinned_"))
    ]
    assert {item["classification"] for item in hit_and_pinned_comparisons} == {
        "bootstrap"
    }
    assert _status(report, "hit_reacquire_vs_cache_size") == "passed"
    assert _status(report, "hit_reacquire_step_vs_cache_size") == "passed"
    assert _status(report, "all_pinned_reject_vs_entries") == "passed"
    assert _status(report, "all_pinned_wt_reject_vs_entries") == "passed"
    assert _status(report, "waiting_short_prefill_yield_vs_cached_prefix") == "passed"
    assert not (
        out_dir / "base" / "waiting_short_prefill_yield_4k-2.callgrind"
    ).exists()
    assert (
        out_dir / "candidate" / "waiting_short_prefill_yield_32k-6.callgrind"
    ).exists()
    assert not (out_dir / "base" / "aged_cache_128_dspark-1.callgrind").exists()
    assert not (out_dir / "base" / "host_stats_query_4k-1.callgrind").exists()
    assert not (out_dir / "base" / "gds_intervals_wb_64-2.callgrind").exists()
    assert not (out_dir / "base" / "all_pinned_wt_4k-2.callgrind").exists()
    assert (out_dir / "base" / "gds_recovery_128-2.callgrind").exists()
    assert (out_dir / "candidate" / "aged_cache_128_dspark-1.callgrind").exists()
    assert (out_dir / "candidate" / "gds_intervals_wb_64-2.callgrind").exists()
    assert (out_dir / "candidate" / "all_pinned_wt_16k-6.callgrind").exists()

    # Candidate missing a required toggle or metric symbol must fail immediately.
    bad_nm = tmp_path / "fake-nm-missing-candidate"
    _write_executable(
        bad_nm,
        """#!/bin/sh
echo "0000000000001000 T tokenspeed::Scheduler::SubmitRequests(int)"
echo "0000000000001010 T tokenspeed::Scheduler::NextExecutionPlan(int)"
echo "0000000000001020 T tokenspeed::Scheduler::Advance(int)"
""",
    )
    bad_exit = guard.main(
        [
            "instructions",
            "--candidate",
            str(candidate_dir),
            "--base",
            str(base_dir),
            "--output",
            str(tmp_path / "out-bad"),
            "--valgrind",
            str(valgrind_script),
            "--callgrind-annotate",
            str(annotate_script),
            "--nm",
            str(bad_nm),
        ]
    )
    assert bad_exit == 2


def test_run_instructions_bootstraps_write_through_when_base_has_write_back_only(
    tmp_path,
):
    candidate_dir = tmp_path / "candidate"
    base_dir = tmp_path / "base"
    candidate_dir.mkdir()
    base_dir.mkdir()

    all_binaries = {case.binary for case in guard.INSTRUCTION_CASES}
    for binary in all_binaries:
        (candidate_dir / binary).write_text("candidate\n", encoding="utf-8")
        (base_dir / binary).write_text("base\n", encoding="utf-8")

    nm_script = tmp_path / "fake-nm"
    _write_executable(
        nm_script,
        """#!/bin/sh
set -eu
for arg do bin="$arg"; done
name="${bin##*/}"
dir="${bin%/*}"
side="${dir##*/}"
echo "0000000000001000 T tokenspeed::Scheduler::SubmitRequests(int)"
echo "0000000000001010 T tokenspeed::Scheduler::NextExecutionPlan(int)"
echo "0000000000001020 T tokenspeed::Scheduler::Advance(int)"
echo "0000000000001030 T tokenspeed::CacheCoordinator::Admit(int)"
if [ "$name" = "tokenspeed_scheduler_host_stats_benchmark" ]; then
  echo "0000000000002000 W tokenspeed::benchmark::HostStatsWorkload::RunQueryStep(int)"
  echo "0000000000002010 W tokenspeed::benchmark::HostStatsWorkload::RunMutationStep(int)"
  echo "0000000000002020 T tokenspeed::HostCache::CacheHostBlock(int)"
  echo "0000000000002030 T tokenspeed::HostCache::NumPinnedHostCachedBlocks() const"
fi
if [ "$name" = "tokenspeed_scheduler_aged_cache_benchmark" ]; then
  echo "0000000000003000 W tokenspeed::benchmark::AgedCacheWorkload::RunAdmitStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_hit_and_pinned_benchmark" ]; then
  echo "0000000000004000 W tokenspeed::benchmark::HitAndPinnedWorkload::RunHitReacquireStep(unsigned long)"
  echo "0000000000004010 W tokenspeed::benchmark::HitAndPinnedWorkload::RunAllPinnedRejectStep()"
  if [ "$side" = "candidate" ]; then
    echo "0000000000004020 W tokenspeed::benchmark::HitAndPinnedWorkload::RunAllPinnedWriteThroughRejectStep()"
  fi
fi
if [ "$name" = "tokenspeed_scheduler_gds_benchmark" ]; then
  echo "0000000000005000 T tokenspeed::PlanGdsEviction(int)"
fi
if [ "$name" = "tokenspeed_scheduler_gds_intervals_benchmark" ]; then
  echo "0000000000005010 T tokenspeed::PlanTieredDeviceEviction(int)"
  echo "0000000000005020 T tokenspeed::benchmark::RunGdsIntervalsStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_hybrid_policy_benchmark" ]; then
  echo "0000000000005030 T tokenspeed::PlanGdsEviction(int)"
  echo "0000000000005040 T tokenspeed::benchmark::RunHybridPolicyStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_hybrid_chain_eviction_benchmark" ]; then
  echo "0000000000005048 T tokenspeed::benchmark::RunHybridChainEvictionStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_hybrid_host_segments_benchmark" ]; then
  echo "000000000000504c T tokenspeed::benchmark::RunHybridHostSegmentsStep(int)"
  echo "000000000000504e T tokenspeed::HostCache::AcquireHostSegments(int)"
fi
if [ "$name" = "tokenspeed_scheduler_forward_batch_benchmark" ]; then
  echo "0000000000005050 T tokenspeed::benchmark::BuildForwardBatchStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_block_pool_benchmark" ]; then
  echo "0000000000005060 T tokenspeed::benchmark::RunBlockPoolAcquireStep(int)"
  echo "0000000000005070 T tokenspeed::benchmark::RunBlockPoolReleaseStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_group_allocator_benchmark" ]; then
  echo "0000000000005080 T tokenspeed::benchmark::RunGroupAllocatorStep(int)"
fi
if [ "$name" = "tokenspeed_scheduler_waiting_queue_benchmark" ]; then
  echo "0000000000005090 W tokenspeed::benchmark::WaitingQueueWorkload::RunShortPrefillYieldStep()"
fi
""",
    )

    valgrind_script = tmp_path / "fake-valgrind"
    _write_executable(
        valgrind_script,
        """#!/bin/sh
set -eu
out=""
for arg do
  case "$arg" in
    --callgrind-out-file=*) out="${arg#--callgrind-out-file=}" ;;
  esac
done
stem="${out##*/}"
stem="${stem%.callgrind}"
samples="${stem##*-}"
total=$((1000 + samples * 100))
printf 'events: Ir\\nsummary: %d\\ntotals: %d\\n' "$total" "$total" > "$out"
""",
    )

    annotate_script = tmp_path / "fake-annotate"
    _write_executable(
        annotate_script,
        """#!/bin/sh
set -eu
for arg do callgrind_file="$arg"; done
stem="${callgrind_file##*/}"
stem="${stem%.callgrind}"
samples="${stem##*-}"
cost=$((500 + samples * 50))
printf '  %d (50.00%%)  ???:tokenspeed::CacheCoordinator::Admit(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::HostCache::NumPinnedHostCachedBlocks() [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::HostCache::CacheHostBlock(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::HostCache::AcquireHostSegments(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::PlanGdsEviction(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::PlanTieredDeviceEviction(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::benchmark::RunBlockPoolAcquireStep(int) [/bench]\\n' "$cost"
printf '  %d (50.00%%)  ???:tokenspeed::benchmark::RunBlockPoolReleaseStep(int) [/bench]\\n' "$cost"
""",
    )

    out_dir = tmp_path / "out"
    exit_code = guard.main(
        [
            "instructions",
            "--candidate",
            str(candidate_dir),
            "--base",
            str(base_dir),
            "--output",
            str(out_dir),
            "--valgrind",
            str(valgrind_script),
            "--callgrind-annotate",
            str(annotate_script),
            "--nm",
            str(nm_script),
        ]
    )
    assert exit_code == 0
    report = json.loads((out_dir / "instructions.json").read_text(encoding="utf-8"))
    assert report["status"] == "bootstrap"
    wb_comparisons = [
        item
        for item in report["comparisons"]
        if item["case"].startswith(("hit_reacquire_", "all_pinned_reject_"))
    ]
    assert {item["classification"] for item in wb_comparisons} == {"within_budget"}
    wt_comparisons = [
        item
        for item in report["comparisons"]
        if item["case"].startswith("all_pinned_wt_")
    ]
    assert {item["classification"] for item in wt_comparisons} == {"bootstrap"}
    assert (out_dir / "base" / "all_pinned_reject_1k-2.callgrind").exists()
    assert not (out_dir / "base" / "all_pinned_wt_4k-2.callgrind").exists()
    assert (out_dir / "candidate" / "all_pinned_wt_4k-2.callgrind").exists()


def test_a_candidate_without_benchmarks_is_an_error(tmp_path):
    exit_code = guard.main(
        [
            "instructions",
            "--candidate",
            str(tmp_path / "missing"),
            "--base",
            "",
            "--output",
            str(tmp_path / "out"),
            "--valgrind",
            "valgrind",
            "--callgrind-annotate",
            "callgrind_annotate",
            "--nm",
            "nm",
        ]
    )
    assert exit_code == 2


@pytest.mark.parametrize(
    ("inherited", "expected"),
    [
        (None, "glibc.malloc.tcache_count=65535"),
        (
            "glibc.malloc.arena_max=1",
            "glibc.malloc.arena_max=1:glibc.malloc.tcache_count=65535",
        ),
    ],
)
def test_only_callgrind_runs_use_the_large_thread_cache(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    inherited: str | None,
    expected: str,
) -> None:
    if inherited is None:
        monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    else:
        monkeypatch.setenv("GLIBC_TUNABLES", inherited)
    seen = tmp_path / "seen"
    seen.mkdir()
    valgrind_script = tmp_path / "fake-valgrind"
    _write_executable(
        valgrind_script,
        f"""#!/bin/sh
set -eu
printf '%s' "${{GLIBC_TUNABLES-}}" > "{seen}/valgrind"
for arg do
  case "$arg" in
    --callgrind-out-file=*) out="${{arg#--callgrind-out-file=}}" ;;
  esac
done
stem="${{out%.callgrind}}"
printf 'totals: %d\\n' "$((1000 + ${{stem##*-}} * 100))" > "$out"
""",
    )
    annotate_script = tmp_path / "fake-annotate"
    _write_executable(
        annotate_script,
        f"""#!/bin/sh
printf '%s' "${{GLIBC_TUNABLES-}}" > "{seen}/annotate"
""",
    )
    case = guard.InstructionCase(
        "forward_batch",
        guard.FORWARD_BATCH,
        ("64", "4096"),
        2,
        12,
        guard.FORWARD_BATCH_FUNCTIONS,
        guard.FORWARD_BATCH_METRICS,
    )

    counts = guard.measure_instructions(
        case, tmp_path, str(valgrind_script), str(annotate_script), tmp_path
    )

    assert counts == {"build": 100.0}
    assert (seen / "valgrind").read_text(encoding="utf-8") == expected
    assert (seen / "annotate").read_text(encoding="utf-8") == (inherited or "")
