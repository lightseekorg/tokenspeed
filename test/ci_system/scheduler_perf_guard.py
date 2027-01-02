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

"""Guard the C++ scheduler's CPU cost against regressions.

Compares a base and a candidate build of the scheduler's CPU benchmarks.

``instructions`` counts the instructions the scheduler's API calls execute
under Callgrind. The count is deterministic for a given binary, so any change
beyond a small budget is a real change in work: this suite blocks. It also
checks that a full-cache admission does not get costlier as the cache grows,
and that a decode round's admission does not get costlier as contexts grow.

``timing`` measures thread CPU time of alternating base and candidate
processes on the full-size workloads. It also sees memory effects that
instruction counts miss (cache misses, prefetching), but shared CI machines
are noisy, so it only reports.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FULL_CACHE = "tokenspeed_scheduler_full_cache_benchmark"
DECODE_ROUNDS = "tokenspeed_scheduler_decode_rounds_benchmark"
HOST_STATS = "tokenspeed_scheduler_host_stats_benchmark"
WAITING_QUEUE = "tokenspeed_scheduler_waiting_queue_benchmark"
AGED_CACHE = "tokenspeed_scheduler_aged_cache_benchmark"
HIT_AND_PINNED = "tokenspeed_scheduler_hit_and_pinned_benchmark"
GDS_RECOVERY = "tokenspeed_scheduler_gds_benchmark"
GDS_INTERVALS = "tokenspeed_scheduler_gds_intervals_benchmark"
HYBRID_POLICY = "tokenspeed_scheduler_hybrid_policy_benchmark"
HYBRID_CHAIN_EVICTION = "tokenspeed_scheduler_hybrid_chain_eviction_benchmark"
HYBRID_HOST_SEGMENTS = "tokenspeed_scheduler_hybrid_host_segments_benchmark"
FORWARD_BATCH = "tokenspeed_scheduler_forward_batch_benchmark"
BLOCK_POOL = "tokenspeed_scheduler_block_pool_benchmark"
GROUP_ALLOCATOR = "tokenspeed_scheduler_group_allocator_benchmark"

# The scheduler API calls a benchmark process makes inside its measured region.
API_FUNCTIONS = (
    "tokenspeed::Scheduler::SubmitRequests(",
    "tokenspeed::Scheduler::NextExecutionPlan(",
    "tokenspeed::Scheduler::Advance(",
)
ADMIT_FUNCTION = "tokenspeed::CacheCoordinator::Admit("

# Host summary step wrapping all four getters (HostPoolTotalBlocks,
# HostPoolFreeBlocks, HostPoolCachedBlocks, HostPoolPinnedBlocks), plus the
# write-side Host mutation step that guards against moving query cost to writes.
HOST_QUERY_FUNCTIONS = ("tokenspeed::benchmark::HostStatsWorkload::RunQueryStep(",)
HOST_PINNED_FUNCTION = "tokenspeed::HostCache::NumPinnedHostCachedBlocks("
HOST_MUTATION_FUNCTIONS = (
    "tokenspeed::benchmark::HostStatsWorkload::RunMutationStep(",
)
HOST_REGISTER_FUNCTION = "tokenspeed::HostCache::CacheHostBlock("
AGED_ADMIT_FUNCTIONS = ("tokenspeed::benchmark::AgedCacheWorkload::RunAdmitStep(",)
HIT_REACQUIRE_FUNCTIONS = (
    "tokenspeed::benchmark::HitAndPinnedWorkload::RunHitReacquireStep(",
)
ALL_PINNED_REJECT_FUNCTIONS = (
    "tokenspeed::benchmark::HitAndPinnedWorkload::RunAllPinnedRejectStep(",
)
ALL_PINNED_WT_REJECT_FUNCTIONS = (
    "tokenspeed::benchmark::HitAndPinnedWorkload::RunAllPinnedWriteThroughRejectStep(",
)
GDS_EVICTION_FUNCTION = "tokenspeed::PlanGdsEviction("
GDS_TIERED_EVICTION_FUNCTION = "tokenspeed::PlanTieredDeviceEviction("
GDS_RECOVERY_FUNCTIONS = (GDS_EVICTION_FUNCTION,)
GDS_INTERVALS_FUNCTIONS = ("tokenspeed::benchmark::RunGdsIntervalsStep(",)
HYBRID_POLICY_FUNCTIONS = ("tokenspeed::benchmark::RunHybridPolicyStep(",)
HYBRID_CHAIN_EVICTION_FUNCTIONS = (
    "tokenspeed::benchmark::RunHybridChainEvictionStep(",
)
HYBRID_HOST_SEGMENTS_FUNCTIONS = ("tokenspeed::benchmark::RunHybridHostSegmentsStep(",)
HOST_SEGMENTS_ACQUIRE_FUNCTION = "tokenspeed::HostCache::AcquireHostSegments("
FORWARD_BATCH_FUNCTIONS = ("tokenspeed::benchmark::BuildForwardBatchStep(",)
BLOCK_POOL_ACQUIRE_FUNCTION = "tokenspeed::benchmark::RunBlockPoolAcquireStep("
BLOCK_POOL_RELEASE_FUNCTION = "tokenspeed::benchmark::RunBlockPoolReleaseStep("
BLOCK_POOL_FUNCTIONS = (
    BLOCK_POOL_ACQUIRE_FUNCTION,
    BLOCK_POOL_RELEASE_FUNCTION,
)
GROUP_ALLOCATOR_FUNCTIONS = ("tokenspeed::benchmark::RunGroupAllocatorStep(",)
WAITING_SHORT_PREFILL_YIELD_FUNCTIONS = (
    "tokenspeed::benchmark::WaitingQueueWorkload::RunShortPrefillYieldStep(",
)

SCHEDULER_API_METRICS: tuple[tuple[str, str | None], ...] = (
    ("api", None),
    ("admit", ADMIT_FUNCTION),
)
HOST_QUERY_METRICS: tuple[tuple[str, str | None], ...] = (
    ("query", None),
    ("pinned", HOST_PINNED_FUNCTION),
)
HOST_MUTATION_METRICS: tuple[tuple[str, str | None], ...] = (
    ("mutate", None),
    ("register", HOST_REGISTER_FUNCTION),
)
AGED_ADMIT_METRICS: tuple[tuple[str, str | None], ...] = (("admit", ADMIT_FUNCTION),)
HIT_AND_PINNED_METRICS: tuple[tuple[str, str | None], ...] = (
    ("step", None),
    ("admit", ADMIT_FUNCTION),
)
GDS_RECOVERY_METRICS: tuple[tuple[str, str | None], ...] = (("plan", None),)
GDS_INTERVALS_METRICS: tuple[tuple[str, str | None], ...] = (
    ("step", None),
    ("plan", GDS_TIERED_EVICTION_FUNCTION),
)
HYBRID_POLICY_METRICS: tuple[tuple[str, str | None], ...] = (
    ("step", None),
    ("gds", GDS_EVICTION_FUNCTION),
)
HYBRID_CHAIN_EVICTION_METRICS: tuple[tuple[str, str | None], ...] = (
    ("step", None),
    ("admit", ADMIT_FUNCTION),
)
HYBRID_HOST_SEGMENTS_METRICS: tuple[tuple[str, str | None], ...] = (
    ("step", None),
    ("acquire", HOST_SEGMENTS_ACQUIRE_FUNCTION),
)
FORWARD_BATCH_METRICS: tuple[tuple[str, str | None], ...] = (("build", None),)
BLOCK_POOL_METRICS: tuple[tuple[str, str | None], ...] = (
    ("total", None),
    ("acquire", BLOCK_POOL_ACQUIRE_FUNCTION),
    ("release", BLOCK_POOL_RELEASE_FUNCTION),
)
GROUP_ALLOCATOR_METRICS: tuple[tuple[str, str | None], ...] = (("step", None),)
WAITING_SHORT_PREFILL_YIELD_METRICS: tuple[tuple[str, str | None], ...] = (
    ("step", None),
)

# Instruction counts are exact, so the budget only absorbs incidental code
# changes (a check, a branch) rather than measurement noise.
MAX_INSTRUCTION_REGRESSION = 0.02


@dataclass(frozen=True)
class InstructionCase:
    """A benchmark run whose per-sample instructions are compared.

    The process runs ``low`` and then ``high`` samples; the per-sample count
    is the difference divided by ``high - low``, which cancels setup work
    (filling the cache, prefilling the prompts) that the measured calls
    also perform.
    """

    name: str
    binary: str
    args: tuple[str, ...]
    low: int
    high: int
    toggle_functions: tuple[str, ...]
    metrics: tuple[tuple[str, str | None], ...]

    def required_symbols(self) -> tuple[str, ...]:
        """Toggle and inclusive-metric function prefixes Callgrind must see."""
        return (
            *self.toggle_functions,
            *(prefix for _, prefix in self.metrics if prefix is not None),
        )

    def command(self, bin_dir: Path, samples: int) -> list[str]:
        if self.binary == FULL_CACHE:
            # POOL PAGE REQUEST BATCH HIT, then WARMUPS REPEATS MODE.
            return [
                str(bin_dir / self.binary),
                *self.args,
                "0",
                str(samples),
                "lifecycle",
            ]
        if self.binary == DECODE_ROUNDS:
            # PAGE CONTEXT REQUESTS DECODE_TOKENS, then WARMUP_ROUNDS ROUNDS.
            return [str(bin_dir / self.binary), *self.args, "0", str(samples)]
        if self.binary == HOST_STATS:
            # ENTRIES_PER_GROUP NUM_GROUPS PINNED_ENTRIES OPS_PER_SAMPLE MODE;
            # WARMUPS REPEATS precede the explicit MODE argument.
            entries_per_group, num_groups, pinned, ops_per_sample, mode = self.args
            return [
                str(bin_dir / self.binary),
                entries_per_group,
                num_groups,
                pinned,
                ops_per_sample,
                "0",
                str(samples),
                mode,
            ]
        if self.binary == WAITING_QUEUE:
            # ACTIVE WAITING CONTEXT DECODE MODE; WARMUPS ROUNDS precede MODE.
            active, waiting, context, decode_tokens, mode = self.args
            return [
                str(bin_dir / self.binary),
                active,
                waiting,
                context,
                decode_tokens,
                "0",
                str(samples),
                mode,
            ]
        if self.binary == AGED_CACHE:
            # PARENTS PACKING GRANULARITY HISTORY AGE_ROUNDS EVICT_PERCENT CHUNK,
            # then WARMUPS REPEATS.
            return [str(bin_dir / self.binary), *self.args, "0", str(samples)]
        if self.binary == HIT_AND_PINNED:
            # BRANCHES PAGES_PER_BRANCH QUERY_PAGES OPS_PER_SAMPLE MODE;
            # WARMUPS REPEATS precede the explicit MODE argument.
            branches, pages_per_branch, query_pages, ops_per_sample, mode = self.args
            return [
                str(bin_dir / self.binary),
                branches,
                pages_per_branch,
                query_pages,
                ops_per_sample,
                "0",
                str(samples),
                mode,
            ]
        if self.binary == GDS_RECOVERY:
            # CHECKPOINT_COUNT ITERATIONS DEMANDED_STATE_BLOCKS.
            points, demand = self.args
            return [str(bin_dir / self.binary), points, str(samples), demand]
        if self.binary == GDS_INTERVALS:
            # POINTS PAGES_PER_CHECKPOINT CUT_PAGES POLICY ITERATIONS.
            return [str(bin_dir / self.binary), *self.args, str(samples)]
        if self.binary == HYBRID_POLICY:
            # POLICY HOST_MODE POINTS ITERATIONS KV_BLOCKS.
            policy, host_mode, points, kv_blocks = self.args
            return [
                str(bin_dir / self.binary),
                policy,
                host_mode,
                points,
                str(samples),
                kv_blocks,
            ]
        if self.binary == HYBRID_CHAIN_EVICTION:
            # MODE CHAIN_PAGES EVICT_PAGES WARMUPS REPEATS.
            return [str(bin_dir / self.binary), *self.args, "0", str(samples)]
        if self.binary == HYBRID_HOST_SEGMENTS:
            # MODE NUM_SESSIONS BLOCKS_PER_SESSION SEGMENTS_PER_STEP WARMUPS REPEATS.
            return [str(bin_dir / self.binary), *self.args, "0", str(samples)]
        if self.binary in (FORWARD_BATCH, BLOCK_POOL, GROUP_ALLOCATOR):
            # Fixed workload args followed by sample/repeat count.
            return [str(bin_dir / self.binary), *self.args, str(samples)]
        raise GuardError(f"unsupported instruction benchmark {self.binary}")


# Small enough for Callgrind, large enough that per-page and per-block work
# dominates. The scaling pairs differ only in cache size, context length,
# Host L2 entry count, or Host cache-group count.
INSTRUCTION_CASES = (
    InstructionCase(
        "full_cache_256k_hit0",
        FULL_CACHE,
        ("262144", "64", "32768", "16", "0"),
        1,
        3,
        API_FUNCTIONS,
        SCHEDULER_API_METRICS,
    ),
    InstructionCase(
        "full_cache_256k_hit90",
        FULL_CACHE,
        ("262144", "64", "32768", "16", "90"),
        1,
        3,
        API_FUNCTIONS,
        SCHEDULER_API_METRICS,
    ),
    InstructionCase(
        "full_cache_1m_hit0",
        FULL_CACHE,
        ("1048576", "64", "32768", "16", "0"),
        1,
        3,
        API_FUNCTIONS,
        SCHEDULER_API_METRICS,
    ),
    InstructionCase(
        "decode_8k",
        DECODE_ROUNDS,
        ("16", "8192", "64", "8"),
        10,
        40,
        API_FUNCTIONS,
        SCHEDULER_API_METRICS,
    ),
    InstructionCase(
        "decode_64k",
        DECODE_ROUNDS,
        ("16", "65536", "64", "8"),
        10,
        40,
        API_FUNCTIONS,
        SCHEDULER_API_METRICS,
    ),
    InstructionCase(
        "host_stats_query_4k",
        HOST_STATS,
        ("1024", "4", "256", "100", "query"),
        1,
        11,
        HOST_QUERY_FUNCTIONS,
        HOST_QUERY_METRICS,
    ),
    InstructionCase(
        "host_stats_query_16k",
        HOST_STATS,
        ("4096", "4", "256", "100", "query"),
        1,
        11,
        HOST_QUERY_FUNCTIONS,
        HOST_QUERY_METRICS,
    ),
    InstructionCase(
        "host_stats_query_4k_g1",
        HOST_STATS,
        ("4096", "1", "256", "100", "query"),
        1,
        11,
        HOST_QUERY_FUNCTIONS,
        HOST_QUERY_METRICS,
    ),
    InstructionCase(
        "host_stats_mutations_4k",
        HOST_STATS,
        ("1024", "4", "256", "1", "mutations"),
        10,
        60,
        HOST_MUTATION_FUNCTIONS,
        HOST_MUTATION_METRICS,
    ),
    InstructionCase(
        "host_stats_mutations_16k",
        HOST_STATS,
        ("4096", "4", "256", "1", "mutations"),
        10,
        60,
        HOST_MUTATION_FUNCTIONS,
        HOST_MUTATION_METRICS,
    ),
    InstructionCase(
        "waiting_full_slots_256",
        WAITING_QUEUE,
        ("8", "256", "256", "4", "full_slots"),
        5,
        25,
        API_FUNCTIONS,
        SCHEDULER_API_METRICS,
    ),
    InstructionCase(
        "waiting_full_slots_1024",
        WAITING_QUEUE,
        ("8", "1024", "256", "4", "full_slots"),
        5,
        25,
        API_FUNCTIONS,
        SCHEDULER_API_METRICS,
    ),
    InstructionCase(
        "waiting_short_prefill_yield_4k",
        WAITING_QUEUE,
        ("1", "64", "4096", "1", "short_prefill_yield"),
        2,
        6,
        WAITING_SHORT_PREFILL_YIELD_FUNCTIONS,
        WAITING_SHORT_PREFILL_YIELD_METRICS,
    ),
    InstructionCase(
        "waiting_short_prefill_yield_32k",
        WAITING_QUEUE,
        ("1", "64", "32768", "1", "short_prefill_yield"),
        2,
        6,
        WAITING_SHORT_PREFILL_YIELD_FUNCTIONS,
        WAITING_SHORT_PREFILL_YIELD_METRICS,
    ),
    InstructionCase(
        "aged_cache_128_dspark",
        AGED_CACHE,
        ("128", "dspark", "128", "2048", "2", "20", "1024"),
        1,
        4,
        AGED_ADMIT_FUNCTIONS,
        AGED_ADMIT_METRICS,
    ),
    InstructionCase(
        "aged_cache_512_dspark",
        AGED_CACHE,
        ("512", "dspark", "128", "2048", "2", "20", "1024"),
        1,
        4,
        AGED_ADMIT_FUNCTIONS,
        AGED_ADMIT_METRICS,
    ),
    InstructionCase(
        "hit_reacquire_16k",
        HIT_AND_PINNED,
        ("1024", "16", "16", "4", "hit_reacquire"),
        1,
        11,
        HIT_REACQUIRE_FUNCTIONS,
        HIT_AND_PINNED_METRICS,
    ),
    InstructionCase(
        "hit_reacquire_64k",
        HIT_AND_PINNED,
        ("4096", "16", "16", "4", "hit_reacquire"),
        1,
        11,
        HIT_REACQUIRE_FUNCTIONS,
        HIT_AND_PINNED_METRICS,
    ),
    InstructionCase(
        "all_pinned_reject_1k",
        HIT_AND_PINNED,
        ("64", "16", "4", "4", "all_pinned_reject"),
        2,
        12,
        ALL_PINNED_REJECT_FUNCTIONS,
        HIT_AND_PINNED_METRICS,
    ),
    InstructionCase(
        "all_pinned_reject_4k",
        HIT_AND_PINNED,
        ("256", "16", "4", "4", "all_pinned_reject"),
        2,
        12,
        ALL_PINNED_REJECT_FUNCTIONS,
        HIT_AND_PINNED_METRICS,
    ),
    InstructionCase(
        "all_pinned_wt_4k",
        HIT_AND_PINNED,
        ("256", "16", "4", "4", "all_pinned_reject_write_through"),
        2,
        6,
        ALL_PINNED_WT_REJECT_FUNCTIONS,
        HIT_AND_PINNED_METRICS,
    ),
    InstructionCase(
        "all_pinned_wt_16k",
        HIT_AND_PINNED,
        ("1024", "16", "4", "4", "all_pinned_reject_write_through"),
        2,
        6,
        ALL_PINNED_WT_REJECT_FUNCTIONS,
        HIT_AND_PINNED_METRICS,
    ),
    InstructionCase(
        "gds_recovery_128",
        GDS_RECOVERY,
        ("128", "4"),
        2,
        12,
        GDS_RECOVERY_FUNCTIONS,
        GDS_RECOVERY_METRICS,
    ),
    InstructionCase(
        "gds_recovery_512",
        GDS_RECOVERY,
        ("512", "4"),
        2,
        12,
        GDS_RECOVERY_FUNCTIONS,
        GDS_RECOVERY_METRICS,
    ),
    InstructionCase(
        "gds_intervals_wb_64",
        GDS_INTERVALS,
        ("64", "4", "4", "write_back"),
        2,
        12,
        GDS_INTERVALS_FUNCTIONS,
        GDS_INTERVALS_METRICS,
    ),
    InstructionCase(
        "gds_intervals_wb_256",
        GDS_INTERVALS,
        ("256", "4", "4", "write_back"),
        2,
        12,
        GDS_INTERVALS_FUNCTIONS,
        GDS_INTERVALS_METRICS,
    ),
    InstructionCase(
        "gds_intervals_wt_64",
        GDS_INTERVALS,
        ("64", "4", "4", "write_through"),
        2,
        12,
        GDS_INTERVALS_FUNCTIONS,
        GDS_INTERVALS_METRICS,
    ),
    InstructionCase(
        "gds_intervals_wt_256",
        GDS_INTERVALS,
        ("256", "4", "4", "write_through"),
        2,
        12,
        GDS_INTERVALS_FUNCTIONS,
        GDS_INTERVALS_METRICS,
    ),
    InstructionCase(
        "hybrid_gds_partial_128",
        HYBRID_POLICY,
        ("gds", "partial", "128", "4"),
        2,
        12,
        HYBRID_POLICY_FUNCTIONS,
        HYBRID_POLICY_METRICS,
    ),
    InstructionCase(
        "hybrid_gds_partial_512",
        HYBRID_POLICY,
        ("gds", "partial", "512", "4"),
        2,
        12,
        HYBRID_POLICY_FUNCTIONS,
        HYBRID_POLICY_METRICS,
    ),
    InstructionCase(
        "hybrid_chain_eviction_lru_15k",
        HYBRID_CHAIN_EVICTION,
        ("hybrid_lru", "240", "200"),
        1,
        6,
        HYBRID_CHAIN_EVICTION_FUNCTIONS,
        HYBRID_CHAIN_EVICTION_METRICS,
    ),
    InstructionCase(
        "hybrid_chain_eviction_lru_150k",
        HYBRID_CHAIN_EVICTION,
        ("hybrid_lru", "2400", "200"),
        1,
        6,
        HYBRID_CHAIN_EVICTION_FUNCTIONS,
        HYBRID_CHAIN_EVICTION_METRICS,
    ),
    InstructionCase(
        "hybrid_host_segments_lru_256",
        HYBRID_HOST_SEGMENTS,
        ("lru", "256", "4", "1"),
        2,
        12,
        HYBRID_HOST_SEGMENTS_FUNCTIONS,
        HYBRID_HOST_SEGMENTS_METRICS,
    ),
    InstructionCase(
        "hybrid_host_segments_lru_2048",
        HYBRID_HOST_SEGMENTS,
        ("lru", "2048", "4", "1"),
        2,
        12,
        HYBRID_HOST_SEGMENTS_FUNCTIONS,
        HYBRID_HOST_SEGMENTS_METRICS,
    ),
    InstructionCase(
        "hybrid_host_segments_aged_tail_first_256",
        HYBRID_HOST_SEGMENTS,
        ("lru_tail_first_aged", "256", "4", "1"),
        2,
        8,
        HYBRID_HOST_SEGMENTS_FUNCTIONS,
        HYBRID_HOST_SEGMENTS_METRICS,
    ),
    InstructionCase(
        "hybrid_host_segments_aged_tail_first_1024",
        HYBRID_HOST_SEGMENTS,
        ("lru_tail_first_aged", "1024", "4", "1"),
        2,
        8,
        HYBRID_HOST_SEGMENTS_FUNCTIONS,
        HYBRID_HOST_SEGMENTS_METRICS,
    ),
    InstructionCase(
        "forward_batch_4k",
        FORWARD_BATCH,
        ("64", "4096"),
        2,
        12,
        FORWARD_BATCH_FUNCTIONS,
        FORWARD_BATCH_METRICS,
    ),
    InstructionCase(
        "forward_batch_16k",
        FORWARD_BATCH,
        ("64", "16384"),
        2,
        12,
        FORWARD_BATCH_FUNCTIONS,
        FORWARD_BATCH_METRICS,
    ),
    InstructionCase(
        "block_pool_frag_1536",
        BLOCK_POOL,
        ("1536", "1152"),
        1,
        3,
        BLOCK_POOL_FUNCTIONS,
        BLOCK_POOL_METRICS,
    ),
    InstructionCase(
        "block_pool_frag_6144",
        BLOCK_POOL,
        ("6144", "4608"),
        1,
        3,
        BLOCK_POOL_FUNCTIONS,
        BLOCK_POOL_METRICS,
    ),
    InstructionCase(
        "group_allocator_4k",
        GROUP_ALLOCATOR,
        ("32", "4096", "1", "4"),
        5,
        25,
        GROUP_ALLOCATOR_FUNCTIONS,
        GROUP_ALLOCATOR_METRICS,
    ),
    InstructionCase(
        "group_allocator_16k",
        GROUP_ALLOCATOR,
        ("32", "16384", "1", "4"),
        5,
        25,
        GROUP_ALLOCATOR_FUNCTIONS,
        GROUP_ALLOCATOR_METRICS,
    ),
)


@dataclass(frozen=True)
class ScalingCheck:
    """``larger`` may cost at most ``max_ratio`` times ``smaller`` per sample."""

    name: str
    metric: str
    smaller: str
    larger: str
    max_ratio: float
    reason: str


SCALING_CHECKS = (
    ScalingCheck(
        "admission_vs_cache_size",
        "api",
        "full_cache_256k_hit0",
        "full_cache_1m_hit0",
        1.10,
        "a full-cache admission evicts the same pages whatever the cache size",
    ),
    ScalingCheck(
        "decode_admit_vs_context",
        "admit",
        "decode_8k",
        "decode_64k",
        1.15,
        "a decode round's admission appends and publishes the same blocks whatever the context length",
    ),
    ScalingCheck(
        "host_pinned_query_vs_entries",
        "pinned",
        "host_stats_query_4k",
        "host_stats_query_16k",
        1.10,
        "Host pinned summary is O(1) per cache group whatever the Host L2 entry count",
    ),
    ScalingCheck(
        "host_summary_query_vs_entries",
        "query",
        "host_stats_query_4k",
        "host_stats_query_16k",
        1.10,
        "Host summary queries do not scale with Host L2 entry count",
    ),
    ScalingCheck(
        "host_pinned_query_vs_groups",
        "pinned",
        "host_stats_query_4k_g1",
        "host_stats_query_4k",
        4.50,
        "Host pinned summary scales at most linearly with cache group count at fixed total entries",
    ),
    ScalingCheck(
        "host_mutations_vs_entries",
        "mutate",
        "host_stats_mutations_4k",
        "host_stats_mutations_16k",
        1.25,
        "Host pin/unpin, register, relocate, and evict do not scan the Host index",
    ),
    ScalingCheck(
        "waiting_queue_full_slots_admit",
        "admit",
        "waiting_full_slots_256",
        "waiting_full_slots_1024",
        1.10,
        "queued prompts must not trigger CacheCoordinator::Admit when request slots are full",
    ),
    ScalingCheck(
        "waiting_queue_full_slots_api",
        "api",
        "waiting_full_slots_256",
        "waiting_full_slots_1024",
        4.50,
        "steady-state decode rounds scale at most linearly with waiting queue length",
    ),
    ScalingCheck(
        "waiting_short_prefill_yield_vs_cached_prefix",
        "step",
        "waiting_short_prefill_yield_4k",
        "waiting_short_prefill_yield_32k",
        1.25,
        "P-role short-prefill-first chunk-yield carry scan does not scale with waiting prompts' cached prefix length",
    ),
    ScalingCheck(
        "aged_cache_admit_vs_parents",
        "admit",
        "aged_cache_128_dspark",
        "aged_cache_512_dspark",
        1.25,
        "multi-group packed eviction in an aged cache stays bounded as parent count grows 4x",
    ),
    ScalingCheck(
        "hit_reacquire_vs_cache_size",
        "admit",
        "hit_reacquire_16k",
        "hit_reacquire_64k",
        1.25,
        "mirrored write-back prefix hit reacquisition does not scale with total cache size",
    ),
    ScalingCheck(
        "hit_reacquire_step_vs_cache_size",
        "step",
        "hit_reacquire_16k",
        "hit_reacquire_64k",
        1.25,
        "mirrored write-back prefix hit probe, admit, and release do not scale with total cache size",
    ),
    ScalingCheck(
        "all_pinned_reject_vs_entries",
        "admit",
        "all_pinned_reject_1k",
        "all_pinned_reject_4k",
        1.25,
        "write-back all-pinned rejection short-circuits via pinned counters without walking ranked segments",
    ),
    ScalingCheck(
        "all_pinned_wt_reject_vs_entries",
        "admit",
        "all_pinned_wt_4k",
        "all_pinned_wt_16k",
        1.25,
        "write-through all-pinned rejection lazily suspends pinned entries once and stays O(groups) without rescanning",
    ),
    ScalingCheck(
        "gds_recovery_vs_chain_depth",
        "plan",
        "gds_recovery_128",
        "gds_recovery_512",
        4.50,
        "single-chain GDS eviction planning scales at most linearly with chain depth",
    ),
    ScalingCheck(
        "gds_intervals_wb_vs_checkpoints",
        "plan",
        "gds_intervals_wb_64",
        "gds_intervals_wb_256",
        1.25,
        "tiered write-back GDS eviction planning stays bounded as checkpoints grow 4x",
    ),
    ScalingCheck(
        "gds_intervals_wt_vs_checkpoints",
        "plan",
        "gds_intervals_wt_64",
        "gds_intervals_wt_256",
        1.25,
        "tiered write-through GDS eviction planning stays bounded as checkpoints grow 4x",
    ),
    ScalingCheck(
        "hybrid_gds_partial_vs_checkpoints",
        "step",
        "hybrid_gds_partial_128",
        "hybrid_gds_partial_512",
        1.25,
        "hybrid GDS admission planning with partial Host mirroring stays bounded as checkpoints grow 4x",
    ),
    ScalingCheck(
        "hybrid_chain_eviction_lru_vs_depth",
        "admit",
        "hybrid_chain_eviction_lru_15k",
        "hybrid_chain_eviction_lru_150k",
        1.50,
        "write-back LRU eviction of a fixed Hybrid suffix must not scale per evicted page with chain depth",
    ),
    ScalingCheck(
        "hybrid_host_segments_lru_vs_sessions",
        "acquire",
        "hybrid_host_segments_lru_256",
        "hybrid_host_segments_lru_2048",
        1.35,
        "write-back LRU Host segment placement must not scan all resident Host State entries as Host L2 grows 8x",
    ),
    ScalingCheck(
        "hybrid_host_segments_aged_tail_first_vs_sessions",
        "acquire",
        "hybrid_host_segments_aged_tail_first_256",
        "hybrid_host_segments_aged_tail_first_1024",
        1.35,
        "tail-first Host segment placement with nonzero retention must not drain aged aligned checkpoints as Host L2 grows 4x",
    ),
    ScalingCheck(
        "forward_batch_vs_released_prefix",
        "build",
        "forward_batch_4k",
        "forward_batch_16k",
        1.15,
        "ForwardBatch construction does not scale with released sliding-window prefix slots",
    ),
    ScalingCheck(
        "block_pool_acquire_vs_parents",
        "acquire",
        "block_pool_frag_1536",
        "block_pool_frag_6144",
        1.35,
        "fragmented BlockPool acquire stays logarithmic as parent count grows 4x",
    ),
    ScalingCheck(
        "block_pool_release_vs_parents",
        "release",
        "block_pool_frag_1536",
        "block_pool_frag_6144",
        1.35,
        "fragmented BlockPool release stays logarithmic as parent count grows 4x",
    ),
    ScalingCheck(
        "group_allocator_vs_logical_slots",
        "step",
        "group_allocator_4k",
        "group_allocator_16k",
        1.15,
        "steady-state sparse GroupAllocator append does not scale with logical prefix length",
    ),
)


@dataclass(frozen=True)
class TimingCase:
    name: str
    binary: str
    args: tuple[str, ...]
    metrics: tuple[str, ...]


# The full-size workloads: a full 200 GiB-equivalent prefix cache admitting
# 16 x 128K prompts, and 256 x 128K-token requests decoding with a verify
# width of 6.
TIMING_CASES = (
    TimingCase(
        "full_cache_hit0",
        FULL_CACHE,
        ("3770160", "64", "131072", "16", "0", "3", "12", "lifecycle"),
        ("first_plan", "publish_plan", "finish"),
    ),
    TimingCase(
        "full_cache_hit90",
        FULL_CACHE,
        ("3770160", "64", "131072", "16", "90", "3", "12", "lifecycle"),
        ("first_plan", "publish_plan", "finish"),
    ),
    TimingCase(
        "full_cache_events_hit0",
        FULL_CACHE,
        ("3770160", "64", "131072", "16", "0", "3", "12", "events"),
        ("first_plan", "publish_plan", "events"),
    ),
    TimingCase(
        "decode_256x128k",
        DECODE_ROUNDS,
        ("64", "131072", "256", "6", "10", "40"),
        ("plan", "advance"),
    ),
    TimingCase(
        "host_stats_query_64k",
        HOST_STATS,
        ("16384", "4", "256", "50000", "3", "10", "query"),
        ("query",),
    ),
)

# Timing budgets: a slowdown must exceed both to count as a regression.
MAX_TIMING_REGRESSION = 0.05
MIN_TIMING_REGRESSION_MS = 0.1


class GuardError(RuntimeError):
    """A benchmark could not be run or its output could not be read."""


def parse_callgrind_totals(text: str) -> int:
    """The total cost a Callgrind output file reports."""
    for line in text.splitlines():
        if line.startswith("totals:") or line.startswith("summary:"):
            return int(line.split()[1])
    raise GuardError("Callgrind output has no totals line")


# "  1,234 (12.34%)  file:function [object]", as callgrind_annotate lists them.
_ANNOTATE_LINE = re.compile(r"^\s*([\d,]+)\s+\([^)]*\)\s+(\S.*)$")


def parse_inclusive_cost(annotate_output: str, function_prefix: str) -> int:
    """The inclusive cost callgrind_annotate lists for a function.

    Only names that start with ``function_prefix`` count: a lambda or template
    instantiated inside the function also mentions its name.
    """
    total = 0
    found = False
    for line in annotate_output.splitlines():
        match = _ANNOTATE_LINE.match(line)
        if not match:
            continue
        _, _, function = match.group(2).partition(":")
        if function.startswith(function_prefix):
            total += int(match.group(1).replace(",", ""))
            found = True
    if not found:
        raise GuardError(f"callgrind_annotate lists no {function_prefix}")
    return total


def per_sample(low_count: int, high_count: int, low: int, high: int) -> float:
    if high <= low:
        raise GuardError("the larger run must have more samples")
    if high_count <= low_count:
        raise GuardError("measured samples recorded no additional instructions")
    return (high_count - low_count) / (high - low)


def _run(command: Sequence[str], log: Path, env: Mapping[str, str] | None) -> str:
    """Runs ``command`` and returns its stdout; ``env`` None inherits ours."""
    completed = subprocess.run(list(command), capture_output=True, text=True, env=env)
    log.write_text(f"$ {' '.join(command)}\n{completed.stderr}", encoding="utf-8")
    if completed.returncode != 0:
        raise GuardError(f"{command[0]} exited {completed.returncode}; see {log}")
    return completed.stdout


def callgrind_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Returns ``environ`` with the largest glibc thread cache bins.

    A thread cache bin keeps few chunks by default. Whether it is full after a
    benchmark's setup depends on the heap layout, and then every measured
    allocation takes malloc's slow path. An unrelated change in setup can flip
    that and move a count by more than the budget. With a large bin, all
    allocations take the same path, and an added allocation still counts. 65535
    chunks per bin is the most that glibc accepts.
    """
    tunables = [environ.get("GLIBC_TUNABLES", ""), "glibc.malloc.tcache_count=65535"]
    return {**environ, "GLIBC_TUNABLES": ":".join(filter(None, tunables))}


def measure_instructions(
    case: InstructionCase, bin_dir: Path, valgrind: str, annotate: str, work: Path
) -> dict[str, float]:
    counts: dict[int, dict[str, int]] = {}
    for samples in (case.low, case.high):
        out = work / f"{case.name}-{samples}.callgrind"
        command = [
            valgrind,
            "--tool=callgrind",
            "--collect-atstart=no",
            *[f"--toggle-collect={function}*" for function in case.toggle_functions],
            f"--callgrind-out-file={out}",
            *case.command(bin_dir, samples),
        ]
        _run(
            command,
            work / f"{case.name}-{samples}.log",
            env=callgrind_environment(os.environ),
        )
        annotated = _run(
            [annotate, "--inclusive=yes", "--threshold=100", str(out)],
            work / f"{case.name}-{samples}.annotate.log",
            env=None,
        )
        totals_text = out.read_text(encoding="utf-8", errors="replace")
        counts[samples] = {
            metric: (
                parse_callgrind_totals(totals_text)
                if function_prefix is None
                else parse_inclusive_cost(annotated, function_prefix)
            )
            for metric, function_prefix in case.metrics
        }
    return {
        metric: per_sample(
            counts[case.low][metric], counts[case.high][metric], case.low, case.high
        )
        for metric, _ in case.metrics
    }


def classify_instructions(base: float, candidate: float) -> tuple[str, float]:
    change = candidate / base - 1 if base else float("inf")
    if change > MAX_INSTRUCTION_REGRESSION:
        return "regression", change
    if change < -MAX_INSTRUCTION_REGRESSION:
        return "improvement", change
    return "within_budget", change


def evaluate_scaling(
    results: Mapping[str, Mapping[str, float]], check: ScalingCheck
) -> float:
    return results[check.larger][check.metric] / results[check.smaller][check.metric]


def instruction_report(
    base: Mapping[str, Mapping[str, float]] | None,
    candidate: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    comparisons = []
    for case in INSTRUCTION_CASES:
        for metric, _ in case.metrics:
            entry: dict[str, Any] = {
                "case": case.name,
                "metric": metric,
                "candidate": candidate[case.name][metric],
            }
            if base is None or case.name not in base:
                entry["classification"] = "bootstrap"
            else:
                entry["base"] = base[case.name][metric]
                entry["classification"], entry["change"] = classify_instructions(
                    entry["base"], entry["candidate"]
                )
            comparisons.append(entry)
    scaling = []
    for check in SCALING_CHECKS:
        ratio = evaluate_scaling(candidate, check)
        base_ratio = (
            evaluate_scaling(base, check)
            if base is not None and check.smaller in base and check.larger in base
            else None
        )
        if ratio <= check.max_ratio:
            status = "passed"
        elif base_ratio is not None and base_ratio > check.max_ratio:
            # Not this change's doing: report it without blocking.
            status = "preexisting"
        else:
            status = "regression"
        scaling.append(
            {
                "check": check.name,
                "ratio": ratio,
                "base_ratio": base_ratio,
                "max_ratio": check.max_ratio,
                "status": status,
                "reason": check.reason,
            }
        )
    regressed = any(
        item["classification"] == "regression" for item in comparisons
    ) or any(item["status"] == "regression" for item in scaling)
    bootstrap = any(item["classification"] == "bootstrap" for item in comparisons)
    status = "regression" if regressed else ("bootstrap" if bootstrap else "passed")
    return {
        "suite": "instructions",
        "status": status,
        "comparisons": comparisons,
        "scaling": scaling,
    }


def render_instructions(report: Mapping[str, Any]) -> str:
    lines = [
        "## Scheduler instruction counts",
        "",
        f"Status: **{report['status']}**. Instructions per sample in the scheduler's API calls (Callgrind); "
        f"a change above {MAX_INSTRUCTION_REGRESSION:.0%} blocks.",
        "",
        "| Case | Metric | Base | Candidate | Change | Result |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["comparisons"]:
        base = f"{item['base']:,.0f}" if "base" in item else "-"
        change = f"{item['change']:+.2%}" if "change" in item else "-"
        lines.append(
            f"| {item['case']} | {item['metric']} | {base} | {item['candidate']:,.0f} | {change} | "
            f"{item['classification']} |"
        )
    lines += [
        "",
        "| Scaling check | Ratio | Base ratio | Limit | Result |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report["scaling"]:
        base_ratio = (
            f"{item['base_ratio']:.3f}" if item["base_ratio"] is not None else "-"
        )
        lines.append(
            f"| {item['check']} ({item['reason']}) | {item['ratio']:.3f} | {base_ratio} | "
            f"{item['max_ratio']:.2f} | {item['status']} |"
        )
    return "\n".join(lines) + "\n"


def parse_defined_code_symbols(nm_output: str) -> set[str]:
    """Demangled defined code symbol names reported by ``nm -C --defined-only``."""
    symbols: set[str] = set()
    for line in nm_output.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
            symbols.add(parts[2])
    return symbols


def missing_required_symbols(
    defined_symbols: Sequence[str] | set[str], required_symbols: Sequence[str]
) -> list[str]:
    """Return required function prefixes absent from a binary's defined symbols."""
    return [
        prefix
        for prefix in required_symbols
        if not any(symbol.startswith(prefix) for symbol in defined_symbols)
    ]


def _defined_code_symbols(binary_path: Path, nm: str, log: Path) -> set[str]:
    return parse_defined_code_symbols(
        _run([nm, "-C", "--defined-only", str(binary_path)], log, env=None)
    )


def _available(bin_dir: Path | None, binary: str) -> bool:
    return bin_dir is not None and (bin_dir / binary).is_file()


def run_instructions(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    candidate_dir = Path(args.candidate)
    base_dir = Path(args.base) if args.base else None
    symbol_cache: dict[Path, set[str]] = {}

    def defined_symbols(side: str, binary_path: Path) -> set[str]:
        if binary_path not in symbol_cache:
            work = output / side
            work.mkdir(exist_ok=True)
            symbol_cache[binary_path] = _defined_code_symbols(
                binary_path, args.nm, work / f"{binary_path.name}.nm.log"
            )
        return symbol_cache[binary_path]

    for case in INSTRUCTION_CASES:
        if not _available(candidate_dir, case.binary):
            raise GuardError(f"candidate is missing {case.binary}")
        missing = missing_required_symbols(
            defined_symbols("candidate", candidate_dir / case.binary),
            case.required_symbols(),
        )
        if missing:
            raise GuardError(
                f"candidate {case.binary} is missing required symbol(s): {', '.join(missing)}"
            )
    results: dict[str, dict[str, dict[str, float]]] = {"base": {}, "candidate": {}}
    for side, bin_dir in (("base", base_dir), ("candidate", candidate_dir)):
        work = output / side
        work.mkdir(exist_ok=True)
        for case in INSTRUCTION_CASES:
            # A base revision that predates a benchmark, toggle wrapper, or
            # measured function name has no compatible number for it.
            if bin_dir is None or not _available(bin_dir, case.binary):
                continue
            if side == "base" and missing_required_symbols(
                defined_symbols("base", bin_dir / case.binary),
                case.required_symbols(),
            ):
                continue
            results[side][case.name] = measure_instructions(
                case, bin_dir, args.valgrind, args.callgrind_annotate, work
            )
    report = instruction_report(results["base"] or None, results["candidate"])
    (output / "instructions.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    summary = render_instructions(report)
    (output / "instructions.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 1 if report["status"] == "regression" else 0


def round_change(
    base_samples: Sequence[float], candidate_samples: Sequence[float]
) -> tuple[float, float]:
    """Relative and absolute change of one round's median."""
    base = statistics.median(base_samples)
    candidate = statistics.median(candidate_samples)
    return candidate / base - 1, candidate - base


def classify_timing(rounds: Sequence[tuple[float, float]]) -> tuple[str, float, float]:
    """Classify by the round with the median relative change.

    Rounds pair fresh base and candidate processes, so a one-off process-level
    shift moves only its own round.
    """
    relative, absolute = sorted(rounds)[len(rounds) // 2]
    labels = set()
    for change, delta in rounds:
        if change > MAX_TIMING_REGRESSION and delta > MIN_TIMING_REGRESSION_MS:
            labels.add("regression")
        elif change < -MAX_TIMING_REGRESSION and delta < -MIN_TIMING_REGRESSION_MS:
            labels.add("improvement")
    if {"regression", "improvement"} <= labels:
        return "inconclusive", relative, absolute
    if relative > MAX_TIMING_REGRESSION and absolute > MIN_TIMING_REGRESSION_MS:
        return "regression", relative, absolute
    if relative < -MAX_TIMING_REGRESSION and absolute < -MIN_TIMING_REGRESSION_MS:
        return "improvement", relative, absolute
    return "within_budget", relative, absolute


def _cpu_samples(result: Mapping[str, Any], metric: str) -> list[float]:
    try:
        return [float(value) for value in result[metric]["thread_cpu_ms"]["samples"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise GuardError(f"benchmark output has no {metric} samples") from exc


def run_timing(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    candidate_dir = Path(args.candidate)
    base_dir = Path(args.base) if args.base else None
    for case in TIMING_CASES:
        if not _available(candidate_dir, case.binary):
            raise GuardError(f"candidate is missing {case.binary}")
    sides = [("base", base_dir), ("candidate", candidate_dir)]
    pin = ["taskset", "-c", args.cpu] if args.cpu else []
    samples: dict[tuple[str, str, str], list[list[float]]] = {}
    for round_index in range(args.rounds):
        # Alternate which revision runs first, so a drift within a round
        # favors neither.
        order = sides if round_index % 2 == 0 else list(reversed(sides))
        for case in TIMING_CASES:
            for side, bin_dir in order:
                if not _available(bin_dir, case.binary):
                    continue
                stdout = _run(
                    [*pin, str(bin_dir / case.binary), *case.args],
                    output / f"{side}-{case.name}-r{round_index}.log",
                    env=None,
                )
                result = json.loads(stdout)
                for metric in case.metrics:
                    samples.setdefault((side, case.name, metric), []).append(
                        _cpu_samples(result, metric)
                    )
    comparisons = []
    for case in TIMING_CASES:
        for metric in case.metrics:
            candidate = samples[("candidate", case.name, metric)]
            entry: dict[str, Any] = {
                "case": case.name,
                "metric": metric,
                "candidate_ms": statistics.median(
                    [x for run in candidate for x in run]
                ),
            }
            if ("base", case.name, metric) in samples:
                base = samples[("base", case.name, metric)]
                entry["base_ms"] = statistics.median([x for run in base for x in run])
                rounds = [round_change(b, c) for b, c in zip(base, candidate)]
                entry["round_changes"] = [change for change, _ in rounds]
                entry["classification"], entry["change"], entry["delta_ms"] = (
                    classify_timing(rounds)
                )
            else:
                entry["classification"] = "bootstrap"
            comparisons.append(entry)
    report = {"suite": "timing", "rounds": args.rounds, "comparisons": comparisons}
    (output / "timing.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    summary = render_timing(report)
    (output / "timing.md").write_text(summary, encoding="utf-8")
    print(summary)
    for item in comparisons:
        if item["classification"] == "regression":
            print(
                f"::warning title=Scheduler timing::{item['case']} {item['metric']} "
                f"{item['change']:+.1%} ({item['delta_ms']:+.3f} ms)"
            )
    return 0


def render_timing(report: Mapping[str, Any]) -> str:
    lines = [
        "## Scheduler CPU time (report only)",
        "",
        f"Thread CPU P50 in ms per call, {report['rounds']} alternating rounds; the round with the median change "
        f"decides. A regression exceeds both {MAX_TIMING_REGRESSION:.0%} and {MIN_TIMING_REGRESSION_MS} ms. "
        "Shared CI machines are noisy: confirm a reported regression locally.",
        "",
        "| Case | Metric | Base | Candidate | Change | Rounds | Result |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["comparisons"]:
        base = f"{item['base_ms']:.3f}" if "base_ms" in item else "-"
        change = f"{item['change']:+.1%}" if "change" in item else "-"
        rounds = " ".join(f"{value:+.1%}" for value in item.get("round_changes", []))
        lines.append(
            f"| {item['case']} | {item['metric']} | {base} | {item['candidate_ms']:.3f} | {change} | {rounds} | "
            f"{item['classification']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="suite", required=True)
    for name in ("instructions", "timing"):
        command = sub.add_parser(name)
        command.add_argument(
            "--candidate", required=True, help="directory with the candidate benchmarks"
        )
        command.add_argument(
            "--base",
            required=True,
            help="directory with the base benchmarks ('' if none)",
        )
        command.add_argument("--output", required=True)
    sub.choices["instructions"].add_argument("--valgrind", required=True)
    sub.choices["instructions"].add_argument("--callgrind-annotate", required=True)
    sub.choices["instructions"].add_argument("--nm", required=True)
    sub.choices["timing"].add_argument("--rounds", type=int, required=True)
    sub.choices["timing"].add_argument(
        "--cpu", required=True, help="CPU to pin benchmarks to ('' for none)"
    )
    args = parser.parse_args(argv)
    try:
        return (
            run_instructions(args) if args.suite == "instructions" else run_timing(args)
        )
    except GuardError as exc:
        print(f"::error title=Scheduler perf guard::{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
