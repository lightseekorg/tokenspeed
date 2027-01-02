# Scheduler C++ development guide

Use this guide to build and run the scheduler's CPU benchmarks, check C++
include dependencies, reproduce sanitizer builds, and run the custom
`clang-tidy` checks. Run commands from the repository root unless the command
specifies a different working directory.

The route refresh and KV event tests count visited nodes using the same
algorithms as the scheduler. Only builds with
`TOKENSPEED_SCHEDULER_BUILD_TESTS=ON` instantiate the versions that collect
these counters. The standalone wheel and embedded scheduler use the
uninstrumented versions.

CI runs `tokenspeed-scheduler/tests/check_scheduler_instrumentation.py` on the
existing CMake build directories. It checks the compile definitions and the
core archive before linking can discard unused counters. The GCC test build
must contain both counter specializations so a rename cannot silently disable
the production checks.

## Benchmark admission with a full prefix cache

The `tokenspeed_scheduler_full_cache_benchmark` target measures a batch of
long requests against a full cache. The benchmark uses the real C++ scheduler,
prefix matcher, boundary tree, eviction planner, and allocator, but allocates
only CPU metadata. It requires no GPU, model weights, or KV payload.

### Build the full-cache benchmark

Before you build the benchmark, install `nanobind` and `tokenspeed-spdlog` in
your Python environment. Then build the target in Release mode:

```bash
cmake -S tokenspeed-scheduler -B tokenspeed-scheduler/build/full-cache \
  -DCMAKE_BUILD_TYPE=Release \
  -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON \
  -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF
cmake --build tokenspeed-scheduler/build/full-cache \
  --target tokenspeed_scheduler_full_cache_benchmark -j 8
```

### Run the full-cache benchmark

Pass all workload arguments explicitly in the following order:

```text
POOL_PAGES PAGE_SIZE REQUEST_TOKENS BATCH_SIZE HIT_PERCENT WARMUPS REPEATS
```

For 200 GiB at 890 bytes per token, 64-token pages give
`floor(200 * 1024^3 / (890 * 64)) = 3,770,160` usable pages and represent
241,290,240 cached tokens. The scheduler's separate null page does not count
as usable capacity.

The following command measures 16 requests of 128 Ki tokens at four prefix hit
fractions, with five warmups and 34 measured batches per fraction:

```bash
full_cache=tokenspeed-scheduler/build/full-cache
for hit in 0 30 60 90; do
  taskset -c 2 "${full_cache}/tokenspeed_scheduler_full_cache_benchmark" \
    3770160 64 131072 16 "$hit" 5 34
done > full-cache-results.jsonl
```

Before you run the command, replace `2` in `taskset -c 2` with an available,
otherwise idle CPU. Each invocation emits one JSON object with all samples,
median, p95, minimum, and maximum values for both elapsed time and thread CPU
time. Timings are **milliseconds per whole batch**, not per request. Setup
progress goes to stderr.

Report the CPU, compiler, Release build, source revision, affinity, and repeat
count with the results. The benchmark needs several GiB of RAM for millions of
real cache entries. The reported 200 GiB describes the represented KV payload,
not the benchmark's resident set size (RSS).

### Understand the full-cache workload

The workload fixes the following geometry and policies:

- One full-history cache group, one physical page per prefix page, no L2/L3,
  no snapshots, no speculation, no overlap, FIFO request order, and the fused
  engine role.
- Independent histories of `REQUEST_TOKENS` tokens, plus one shorter history
  when needed. Every page has a real chained SHA-256 digest and boundary-tree
  node, published through `CacheCoordinator::CacheCompletedBlocks`. Token IDs
  are deterministic synthetic integers, and histories share no prefix.
- A query shares the requested fraction with a different recent history and
  then diverges. The fraction is a token-prefix fraction **within every
  request**, rounded down to a full page, not the percentage of requests that
  hit. The output includes the actual matched token counts.
- Every sample starts with zero empty pages, every usable page in the prefix
  index, and no active requests. All batch requests retain their pages until
  the final admission. The token budget lets every unmatched prompt complete
  in the same plan. Each request declares one output token, and admission also
  reserves one page for its first decode token.
- Between samples, the benchmark releases query resources without publishing
  query KV and restores evicted historical suffixes outside the timed region.
  It restores real cache contents and chain lengths, advances access epochs,
  and exercises the same workload during warmups. This is a repeated workload,
  not a measurement with flushed CPU caches.

### Interpret full-cache measurements

The benchmark runs two separate measurement passes against this workload: a
cache-phase pass (`RunCacheSample`) and a scheduler pass
(`RunSchedulerSample`). Each pass reports its timings in the following JSON
output fields:

- Cache-phase pass:
  - `hash`: prompt-page hashing, matching the scheduler's lazy prompt hashing.
  - `prepare_keys`: expansion of candidate hashes into cache-group keys.
  - `prefix_probe`: `ProbePromptPrefix` with prepared hashes and keys.
  - `admit_including_eviction`: `Admit`, including victim selection, eviction,
    hit acquisition, and fresh-page allocation.
- Scheduler pass:
  - `submit_requests`: batch submission to the real scheduler.
  - `next_execution_plan`: one real plan build, including hashing, probing,
    admission, and forward-batch construction.

Phase timings sum each request's call over the batch. `Admit` is one
transaction, so its timing includes eviction and allocation rather than
deletion alone. `next_execution_plan` is timed independently and is not
reconstructed by adding phase medians. Request submission is reported
separately. Filling, validation, query cleanup, and full-cache restoration are
excluded. Checks enforce the expected hits, fresh pages, evictions, and
completion of every request's prefill in one plan.

The small-scale `FullCacheBenchmark.*` unit tests also check that every
historical prefix remains fully matchable after restoration and that the
boundary tree agrees with the prefix index.

### Use lifecycle and physical layout modes

The optional final argument selects additional workloads:

- `lifecycle` measures a real two-token generation: submission, the first
  plan, prompt result, publication and first decode plan, final result and
  finish, and cleanup plan.
- `events` runs the same lifecycle with KV events enabled and times their
  draining separately.

For both modes, the benchmark evicts query suffixes, including any final tail,
outside the timed region and then restores all missing historical prefixes.
The number of newly indexed prompt pages excludes the decode reserve and
already cached hits. Both variants validate full restoration before every
sample. Original seven-argument invocations retain the first-plan workload.

An argument after the mode selects the physical layout:

- `sequential`, the default, preserves sequential physical placement.
- `shuffled` acquires all physical slots and returns them in a deterministic
  shuffled order before filling the cache.

Shuffling changes only physical placement. Publication order, prompt tokens,
cache capacity, and target hits remain unchanged. Setup and permutation are
outside the timed region.

### Accept full-cache performance results

To accept performance results, meet the following requirements:

- Alternate baseline and candidate processes at least three times per hit rate
  and mode. Three groups of 34 samples produce 102 samples per revision.
- Run `first`, `lifecycle`, and `events` sequentially on the same CPU.
- Measure startup with zero warmups separately from the steady-state
  distribution.
- Record process maximum RSS separately, for example with `/usr/bin/time -v`,
  and retain the commands, binary hashes, and machine load.
- Aggregate raw samples for wall-time and thread-CPU P50/P95. Sum
  corresponding lifecycle sample rows to compute total API cost; do not sum
  phase medians.

### Record lifecycle traces

The `../record_lifecycle_trace.py` script records public plans, token arrays,
page tables, cache statistics, and events through deterministic request and
result sequences. Covered cases include aborts, delayed cache
acknowledgments, Host stores, State, packing, sharding, replay, and forced
retraction.

To compare revisions, build an isolated native extension for each revision
with matching headers and core, run the driver with `--module-dir` and
`--output`, and compare the parsed JSON. These traces complement the C++ and
Python behavioral suites. They do not expose or depend on hash-slot order.

## Benchmark admission into an aged cache

The `tokenspeed_scheduler_aged_cache_benchmark` target measures one prefill
chunk's admission into a full Device cache whose LCM parents hold entries from
many access epochs, as in a long-running server. Build the target as described
in [Build the full-cache benchmark](#build-the-full-cache-benchmark), but use
`tokenspeed_scheduler_aged_cache_benchmark` as the target.

Pass arguments in the following order:

```text
PARENTS plain|dspark PREFIX_GRANULARITY HISTORY_TOKENS AGE_ROUNDS
EVICT_PERCENT CHUNK_TOKENS WARMUPS REPEATS
```

The workload has the following behavior:

- The geometry uses DeepSeek V4.1 Flash's four cache groups, packed without
  DSpark (`plain`) or with DSpark (`dspark`), as defined in
  `deepseek_v41_geometry.py`. Two cached global groups sit beside the
  replayable SWA and compressor-tail windows. Those windows cache nothing, so
  admitting a chunk requires empty parents.
- The benchmark publishes fresh `HISTORY_TOKENS`-token histories into the
  cached groups until the next history would require eviction. Each of
  `AGE_ROUNDS` rounds evicts `EVICT_PERCENT` of the cached blocks at random and
  fills the cache again. Hole-first placement puts newer histories beside
  older entries.
- Each sample admits the first `CHUNK_TOKENS` chunk of a fresh prompt in every
  group (`admit_including_eviction`), releases its blocks unpublished, and
  refills the cache outside the timed region.

For example, the following command uses 43,231 parents with DSpark packing and
256-token pages:

```bash
full_cache=tokenspeed-scheduler/build/full-cache
taskset -c 2 "${full_cache}/tokenspeed_scheduler_aged_cache_benchmark" \
  43231 dspark 256 32768 3 25 16384 1 20
```

## Benchmark decode rounds with long contexts

The `tokenspeed_scheduler_decode_rounds_benchmark` target measures the steady
state of a decode server. Every request in a batch of long-context requests
decodes in every round and accepts `DECODE_TOKENS` tokens per round (the
verify width), which keeps the block tables growing. Build the target as
described in
[Build the full-cache benchmark](#build-the-full-cache-benchmark), but use
`tokenspeed_scheduler_decode_rounds_benchmark` as the target.

Pass arguments in the following order:

```text
PAGE_SIZE CONTEXT_TOKENS REQUESTS DECODE_TOKENS WARMUP_ROUNDS ROUNDS
```

The prompt for request `i` contains `CONTEXT_TOKENS + i % PAGE_SIZE` tokens,
so requests cross page boundaries in different rounds. Admission reserves part
of each request's generation budget up front, and a table grows only after
decode has used that reserve. Setup prefills every prompt in one plan and
decodes, without measurement, until the tables start to grow.

The output reports thread-CPU and wall time for each round's
`NextExecutionPlan` (`plan`) and for applying its results (`advance`). A
round's admission cost should not depend on context length. Building the
forward batch copies every request's page table, so its cost does depend on
context length.

## Benchmark Host L2 summary queries and mutations

The `tokenspeed_scheduler_host_stats_benchmark` target populates a real
`Scheduler` Host L2 pool across `NUM_GROUPS` cache groups outside the measured
region and retains `PINNED_ENTRIES` references across the groups. It measures
one of the following operations:

- The four Host capacity summary getters (`HostPoolTotalBlocks`,
  `HostPoolFreeBlocks`, `HostPoolCachedBlocks`, and `HostPoolPinnedBlocks`)
  inside `RunQueryStep`.
- A write-side mutation cycle inside `RunMutationStep`, including pin/unpin,
  `CacheHostBlock`, `Relocate`, and eviction on group 0.

Build the target as described in
[Build the full-cache benchmark](#build-the-full-cache-benchmark), but use
`tokenspeed_scheduler_host_stats_benchmark` as the target. Pass arguments in
the following order:

```text
ENTRIES_PER_GROUP NUM_GROUPS PINNED_ENTRIES OPS_PER_SAMPLE WARMUPS REPEATS query|mutations
```

Every sample checks that all four Host summary counts match the populated
state. Missed calls or counter drift fail the run.

## Benchmark waiting queue scaling

The `tokenspeed_scheduler_waiting_queue_benchmark` target prefills
`ACTIVE_REQUESTS` decoding requests and queues `WAITING_REQUESTS` disjoint
`Submitted` prompts behind them. It then measures steady-state decode rounds
with `NextExecutionPlan` and `Advance`. Build the target as described in
[Build the full-cache benchmark](#build-the-full-cache-benchmark), but use
`tokenspeed_scheduler_waiting_queue_benchmark` as the target.

Pass arguments in the following order:

```text
ACTIVE_REQUESTS WAITING_REQUESTS CONTEXT_TOKENS DECODE_TOKENS WARMUPS ROUNDS full_slots|kv_full|short_prefill_yield
```

The final argument selects the capacity condition:

- `full_slots` occupies all `max_batch_size` slots with active decodes. This
  mode verifies that queued prompts neither trigger `CacheCoordinator::Admit`
  nor cause superlinear planning cost.
- `kv_full` leaves request slots open while pinning all remaining Device
  pages, causing queued prompts to hit sustained KV capacity rejection.
- `short_prefill_yield` runs a P-role scheduler with `short-prefill-first` and
  `prefill_chunk_yield_tokens = 4096`: one ongoing long resident prefill
  advances chunk-by-chunk while `WAITING_REQUESTS` bootstrapped prompts share a
  `CONTEXT_TOKENS` cached prefix plus a 5000-token uncached suffix (so nothing
  can carry). This verifies that per-round carry checks do not scale with the
  waiting prompts' cached prefix length.

## Benchmark prefix hit reacquisition and all-pinned rejection

The `tokenspeed_scheduler_hit_and_pinned_benchmark` target populates a fused
scheduler with `BRANCHES` disjoint chains of `PAGES_PER_BRANCH` pages mirrored
on Device and local Host L2. Build the target as described in
[Build the full-cache benchmark](#build-the-full-cache-benchmark), but use
`tokenspeed_scheduler_hit_and_pinned_benchmark` as the target. Pass arguments
in the following order:

```text
BRANCHES PAGES_PER_BRANCH QUERY_PAGES OPS_PER_SAMPLE WARMUPS REPEATS hit_reacquire|all_pinned_reject|all_pinned_reject_write_through
```

- `hit_reacquire` uses write-back, frees setup handles, and repeatedly probes,
  admits, and releases 100% Device prefix hits, exercising Device touch and
  paired Host recency refresh with zero evictions.
- `all_pinned_reject` uses write-back and keeps every setup handle alive so
  100% of Device capacity is pinned. With one prefix-closed write-back group,
  peer sharing is off and Device segment ranking is active. Steady-state
  rejections guard the O(groups) pinned-counter short-circuit
  (`NumEntries - NumPinnedEntries == 0`) and protect against walking ranked
  segments.
- `all_pinned_reject_write_through` uses write-through and
  keeps every setup handle alive so 100% of Device capacity is pinned. Sample 1
  lazily suspends every pinned entry out of `available_order`, and steady-state
  rejected admissions guard O(groups) rejection via
  `PotentiallyEvictableEntries() == 0` without rescanning pinned entries.

## Run the CI performance guard

The `.github/workflows/scheduler-perf-guard.yml` workflow runs on every
scheduler change. It builds the base revision and candidate in the same source
directory and compares them with `test/ci_system/scheduler_perf_guard.py`:

- `instructions` uses Callgrind to count instructions in the scheduler's API
  calls (`SubmitRequests`, `NextExecutionPlan`, and `Advance`) and in
  `CacheCoordinator::Admit` on reduced full-cache, decode, and waiting-queue
  workloads. It also counts instructions in `HostStatsWorkload::RunQueryStep`,
  including an inclusive check on `HostCache::NumPinnedHostCachedBlocks`, and
  `HostStatsWorkload::RunMutationStep`, including
  `HostCache::CacheHostBlock`, for Host L2 summaries and writes. On multi-group
  packed aged caches, it counts instructions in
  `AgedCacheWorkload::RunAdmitStep` while checking `CacheCoordinator::Admit`.
  On mirrored Device+Host caches (write-back and write-through), it counts
  instructions in `HitAndPinnedWorkload::RunHitReacquireStep`,
  `HitAndPinnedWorkload::RunAllPinnedRejectStep`, and
  `HitAndPinnedWorkload::RunAllPinnedWriteThroughRejectStep`, collecting the
  whole step plus an inclusive check on `CacheCoordinator::Admit`. It further
  covers GDS eviction planning (`PlanGdsEviction` on single-chain recovery,
  `RunGdsIntervalsStep` / `PlanTieredDeviceEviction` on 12-group tiered
  write-back and write-through caches, and `RunHybridPolicyStep` /
  `PlanGdsEviction` on hybrid caches with partial Host mirroring), write-back
  LRU eviction of a fixed Hybrid suffix across deep prefix chains
  (`RunHybridChainEvictionStep` and inclusive `CacheCoordinator::Admit`),
  full-pool Hybrid Host L2 write-back LRU segment planning
  (`RunHybridHostSegmentsStep` and inclusive `HostCache::AcquireHostSegments`),
  compact `ForwardBatch` construction (`BuildForwardBatchStep`), fragmented `BlockPool`
  allocation and release (`RunBlockPoolAcquireStep` and
  `RunBlockPoolReleaseStep`), and sparse `GroupAllocator` steady-state appends
  (`RunGroupAllocatorStep`). Each case runs twice with different sample counts
  and takes the difference to cancel setup. The counts are exact, so a change
  of more than 2% fails the job.

  As part of the `instructions` suite, scaling checks also fail the job when
  the candidate regresses and the base does not, including on a new
  benchmark's first run. A full-cache admission must not cost more in a 4x
  larger cache, and a decode round's admission must not cost more with 8x
  longer contexts. Host summary queries must stay O(1) across 4x more Host L2
  entries and scale at most linearly with cache group count. Host write-side
  mutations must not regress to scanning the Host index. Queued prompts must
  not trigger `Admit` or superlinear planning when request slots are full.
  Multi-group packed eviction in an aged cache must stay bounded as parent
  count grows 4x. Mirrored prefix-hit reacquisition (both `Admit` and the full
  probe/admit/release step) must not scale with total cache size (16K to 64K
  pages), write-back all-pinned rejection must short-circuit via pinned
  counters without walking ranked segments, and write-through all-pinned
  rejection must lazily suspend pinned entries once and stay O(groups) without
  rescanning them. Single-chain GDS eviction planning must scale at most
  linearly with chain depth, while 12-group tiered GDS planning (write-back
  and write-through) and hybrid GDS admission planning with partial Host
  mirroring must stay bounded across 4x more checkpoints. Write-back LRU
  eviction of a fixed Hybrid suffix must not scale per evicted page across a
  10x deeper chain (15K to 150K tokens), and full-pool Hybrid Host L2
  write-back LRU segment planning (`HostCache::AcquireHostSegments`) must stay
  bounded across 8x more resident Host sessions (256 to 2,048 sessions) and
  across 4x more multi-turn aged sessions under nonzero checkpoint retention
  with tail-first eviction (256 to 1,024 sessions). `ForwardBatch`
  construction and steady-state sparse `GroupAllocator` appends must not scale
  with 4x longer released prefixes, and fragmented `BlockPool` acquire/release
  must stay logarithmic across 4x more parents. These runs use a large glibc
  thread cache (`glibc.malloc.tcache_count`), so that the state of malloc's free
  lists after setup does not change the counts.

- `timing` runs full-size workloads in alternating base and candidate
  processes and reports thread-CPU medians. The workloads include a full cache
  with and without KV events, 256 x 128K-token decode, and 64K-entry Host
  summary queries. Timing reveals memory effects that instruction counts miss,
  such as cache misses and prefetching. Shared CI machines are noisy, so this
  mode only reports results. Confirm any reported regression locally.

Every pull request starts the workflow. A pull request that changes no
scheduler path skips its jobs, which then pass, so `Instruction counts` can be
a required check. If a change intentionally adds work, it appears as an
instruction regression; explain that change in the pull request.

To run the guard locally, build both revisions' benchmarks and pass their
directories:

```bash
python3 test/ci_system/scheduler_perf_guard.py instructions \
  --base BASE_BIN_DIR --candidate CANDIDATE_BIN_DIR --output perf-guard \
  --valgrind valgrind --callgrind-annotate callgrind_annotate --nm nm
python3 test/ci_system/scheduler_perf_guard.py timing \
  --base BASE_BIN_DIR --candidate CANDIDATE_BIN_DIR --output perf-guard \
  --rounds 3 --cpu 2
```

## Check C++ include dependencies

To check quoted includes under `csrc/`, run the following command from
the repository root:

```bash
python3 tokenspeed-scheduler/tests/check_cpp_architecture.py
```

The pre-commit hook uses the same command. It enforces both the cross-layer
include DAG (direct edges) and declarative file-level forbidden-include rules
evaluated across transitive quoted includes (such as keeping `cache/tier/`
headers off `cache_coordinator.h`/`storage_queries.h` and `cache/prefix/` off
`gds_*` headers). The `tests/cpp_architecture_baseline.json` file records
existing reverse layer dependencies by source and target; unregistered layers,
forbidden-include rules, and stale allowlist entries cannot be baselined. Stale
baseline entries fail the check so
that removed dependencies stay removed. When you intentionally remove an
exception, rerun the command with `--update-baseline` and verify that the diff
only removes that exception.

## Check C++ header self-containment

Every header under `csrc/` must compile cleanly as the sole `#include` of a
C++20 translation unit (and tolerate double inclusion via `#pragma once` or
include guards). After configuring a build directory (which writes
`compile_commands.json`), run:

```bash
python3 tokenspeed-scheduler/tests/check_header_self_containment.py \
  --build-dir tokenspeed-scheduler/build
```

The checker runs in `.github/workflows/scheduler-cpp-test.yml` (on GCC and
ASan/UBSan builds).

## Build with sanitizers

`TOKENSPEED_SCHEDULER_SANITIZE` lists the sanitizers used to build the core
library and every test, benchmark, and binding that links it. The default
value is empty, which disables sanitizers.

CI (`.github/workflows/scheduler-cpp-test.yml`) runs the whole C++ suite in the
following configurations on every scheduler change:

- `gcc` uses `-O1` and `TOKENSPEED_SCHEDULER_WARNINGS_AS_ERRORS=ON`. Any test
  failure or compiler warning fails the job.
- `asan-ubsan` uses `-O1 -g1` and `address;undefined`. AddressSanitizer,
  LeakSanitizer, and UBSan reports fail the job.
- `tsan` uses `-O1 -g1` and `thread`. ThreadSanitizer reports fail the job,
  including data races, lock-order inversions, and races on freed memory.

All three jobs build without `NDEBUG`, so they run debug-only invariant checks.

CI runs the Catch2 binary in parallel shards with a common seed and randomized
order. It compares all reported case names with the binary's test list, rejects
duplicates, and verifies that the ASan job ran and passed
`FixedSlotResource.FreeSlotsArePoisonedUntilHandedOut`. Parameterized cases
retain individual names so each seed range can be filtered and sharded.

```bash
./tokenspeed_scheduler_tests --list-tests --verbosity quiet
./tokenspeed_scheduler_tests 'ClosedLoopRandomTest/*' --rng-seed 1234
```

### Replay the scheduler model tests

Run `./tokenspeed_scheduler_tests '*MatchesModel*'` to compare scheduler decisions
against small reference models. Pass a full name from `--list-tests --verbosity quiet`
to isolate one configuration. The traces have fixed inputs independent of
Catch2's test order. Failures report the action history or the seed and step.

- Cold prompts exercise FIFO and short-first selection, bypass protection,
  resident precedence and per-row token budgets on the P and fused roles.
- The pacer is checked against every five-round history of five actions,
  including capped prefill runs and mixed rounds.
- A linear sequence of related prompts supplies the expected device and host
  eviction buckets after checkpoint publication, tier changes and removal.
- A request-slot ownership ledger follows moves, releases, unbound reservations
  and generation changes across repeated allocations.

### Reproduce ASan and UBSan locally

To reproduce the `asan-ubsan` job, run:

```bash
cmake -S tokenspeed-scheduler -B tokenspeed-scheduler/build/asan \
  -G Ninja -DCMAKE_CXX_FLAGS="-O1 -g1" \
  -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON \
  -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF \
  "-DTOKENSPEED_SCHEDULER_SANITIZE=address;undefined"
cmake --build tokenspeed-scheduler/build/asan --target tokenspeed_scheduler_tests
cd tokenspeed-scheduler/build/asan
ASAN_OPTIONS="\
detect_leaks=1:\
detect_stack_use_after_return=1:\
check_initialization_order=1:\
strict_init_order=1:\
strict_string_checks=1" \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --output-on-failure -j 8
```

To mirror CI's faster sharded execution locally, run `tokenspeed_scheduler_tests`
with `--order rand --rng-seed 1234 --shard-count 4 --shard-index i` for each
index from 0 to 3 under the same `ASAN_OPTIONS` and `UBSAN_OPTIONS`.

ASan stops at its first report, and LeakSanitizer reports leaks at exit.
UBSan only prints reports unless you set `halt_on_error=1`. Install the
compiler's sanitizer runtime libraries before running these commands.

If your environment sets `LD_PRELOAD`, put the compiler's `libasan` first in
that variable; otherwise, ASan refuses to start because its runtime does not
come first. CTest still registers individual tests
(`catch_discover_tests(... DISCOVERY_MODE PRE_TEST)`) for local `ctest` use
without running a sanitized binary at build time.

### Reproduce TSan locally

To reproduce the `tsan` job, run:

```bash
cmake -S tokenspeed-scheduler -B tokenspeed-scheduler/build/tsan \
  -G Ninja -DCMAKE_CXX_FLAGS="-O1 -g1" \
  -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON \
  -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF \
  -DTOKENSPEED_SCHEDULER_SANITIZE=thread
cmake --build tokenspeed-scheduler/build/tsan --target tokenspeed_scheduler_tests
cd tokenspeed-scheduler/build/tsan
TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 \
  setarch "$(uname -m)" -R ctest --output-on-failure -j 8
```

GCC 13's ThreadSanitizer can abort at startup with
`FATAL: ThreadSanitizer: unexpected memory mapping` on kernels with 32 bits of
mmap randomization (`vm.mmap_rnd_bits`), including recent Ubuntu releases.
`setarch -R` disables address-space randomization for the run without root. CI
runs `tsan` on `ubuntu-latest` (writable `/proc/sys`), lowers
`vm.mmap_rnd_bits` to 28, and verifies the setting took effect.

### Verify ASan poisoning coverage

`FixedSlotResource.FreeSlotsArePoisonedUntilHandedOut` runs only in an ASan
build and is skipped otherwise. The `cache/core/fixed_slot_resource.h` header
detects ASan from the compiler (`__SANITIZE_ADDRESS__` or Clang's
`__has_feature(address_sanitizer)`) and poisons every free pooled slot with
`__asan_poison_memory_region`. The slot's memory stays allocated, but ASan
reports a read through a stale pointer to the freed node.

The test uses `__asan_address_is_poisoned` to check that freed slots are
poisoned and handed-out slots are not. CI's `asan-ubsan` job enforces that
this test runs and passes rather than being skipped; confirm the same locally.

## Compiler warnings

The scheduler's own targets build with `-Wall -Wextra
-Wno-missing-field-initializers -Wnon-virtual-dtor -Woverloaded-virtual`.
These targets include the core library, tests, benchmarks, and Python
extension, but exclude Catch2 and nanobind. Designated initializers that
leave members at their defaults are idiomatic in this project.

`TOKENSPEED_SCHEDULER_WARNINGS_AS_ERRORS=ON` adds `-Werror`. GCC continues to
report, without failing on, flow-sensitive warnings that misfire inside
libstdc++ at `-O2`: `maybe-uninitialized`, `free-nonheap-object`, `array-bounds`,
and `stringop-overflow`. GCC 13's `dangling-reference` receives the same
treatment.

## Scheduler clang-tidy plugin

The scheduler C++ lint job builds `scheduler_tidy.so` from
`tokenspeed-scheduler/tests/clang_tidy/` and loads its `tokenspeed-*` checks
into the existing `clang-tidy` pass:

- `tokenspeed-ceil-div`: in `tokenspeed-scheduler/csrc/`, use `CeilDiv(n, d)`
  from `utils.h` for a non-negative count and positive divisor. The check flags
  built-in integer division shaped like `(n + d - 1) / d` or
  `(n + (d - 1)) / d`, including swapped addends, macro expansions, and
  instantiated templates. It compares operand trees, ignores range-preserving
  integer casts, and skips potentially side-effecting divisors and the helper
  itself. It does not prove arithmetic bounds or rewrite code.
- `tokenspeed-widen-before-multiply`: in `tokenspeed-scheduler/csrc/` and
  `tokenspeed-scheduler/bindings/`, the check flags non-constant 32-bit or
  narrower integer multiplications whose result is explicitly or implicitly
  widened to a wider integer type. These cases include `CheckedInt32(a * b)`,
  `static_cast<int64_t>(a * b)`, `int64_t{a * b}`, container indexing, and
  pointer arithmetic or subscripts. Widen a factor before multiplying.
- `tokenspeed-implicit-narrowing`: in `tokenspeed-scheduler/csrc/` and
  `tokenspeed-scheduler/bindings/`, the check flags implicit integer narrowing
  from wider than 32 bits to 32 bits or narrower, including narrowing compound
  assignments. It skips compile-time constants proven to fit in the target
  range. Validate the value against the destination range before casting, and
  use `CheckedInt32` for signed 32-bit destinations with
  `int64_t`-representable inputs.
- `tokenspeed-pointer-unordered-iteration`: in `tokenspeed-scheduler/csrc/` and
  `tokenspeed-scheduler/bindings/`, the check flags range-based `for` loops,
  explicit `begin`/`cbegin` calls, and iterating `std::ranges::` or
  `std::views::` CPO calls, pipe-form adaptors (`map | std::views::keys`), and
  locally bound standard view adaptors on `std::unordered_map`,
  `std::unordered_set`, `std::unordered_multimap`, and
  `std::unordered_multiset` (including `std::pmr::` and type-aliased
  equivalents) whose key type is a pointer. Iterating in pointer hash order can
  diverge across mirrored ranks; iterate in a deterministic order or suppress
  with `NOLINTNEXTLINE(tokenspeed-pointer-unordered-iteration)` and an
  order-independence reason.
- `tokenspeed-incremental-reserve`: in `tokenspeed-scheduler/csrc/` and
  `tokenspeed-scheduler/bindings/`, the check flags additive self-reserves such
  as `v.reserve(v.size() + n)` or `v.reserve(v.capacity() + n)` (including
  `length()`, `std::size`, `std::ssize`, `std::ranges::size`, and single-value
  `const` local aliases) on `std::vector` and `std::basic_string` (including
  `std::pmr::` and type-aliased equivalents). Reserving exact `size() + n`
  defeats geometric capacity growth and turns repeated appends into O(n^2)
  reallocations. Omit `reserve` for incremental appends, or reserve
  geometrically (`std::max(needed, 2 * v.capacity())`) when preallocating a
  batch. Hash tables and custom containers with their own growth policy are not
  flagged. `const` local alias tracing is flow-insensitive, so one-shot rebuild
  patterns such as saving `v.size() + incoming`, clearing `v`, and then calling
  `v.reserve(total)` should suppress with
  `NOLINTNEXTLINE(tokenspeed-incremental-reserve)`.

### Build and run the plugin

Before you run the helper script, install matching Clang/LLVM development
packages and configure `tokenspeed-scheduler/build/compile_commands.json`. If
you have multiple LLVM versions installed, set `LLVM_CONFIG` to select one.

Use `tokenspeed-scheduler/tests/clang_tidy/run.py` from the repository root to
build and cache `tokenspeed-scheduler/build/scheduler_tidy.so`, run FileCheck
fixtures, or check changed files:

```bash
# Build and cache the plugin, then run the FileCheck fixtures.
python3 tokenspeed-scheduler/tests/clang_tidy/run.py --test

# Check changed scheduler C++ files against HEAD.
# Use --base origin/main to select another base.
python3 tokenspeed-scheduler/tests/clang_tidy/run.py --changed

# Check a specific file. Add --all-checks to run the full .clang-tidy suite.
python3 tokenspeed-scheduler/tests/clang_tidy/run.py \
  tokenspeed-scheduler/csrc/scheduler/scheduler.cpp

# Check all tracked translation units with the full suite and a per-TU cache
# keyed on clang-tidy version, plugin binary, .clang-tidy configs, compile
# flags, and every transitively included header (the same mode CI uses).
python3 tokenspeed-scheduler/tests/clang_tidy/run.py \
  --all-files --all-checks --cache-dir tokenspeed-scheduler/build/tidy-cache
```

`tokenspeed-scheduler/tests/.clang-tidy` disables `clang-analyzer-*` for tests
and benchmarks while keeping it active for production code in `csrc/` and
`bindings/`. Catch2 assertion macros expand into dense branch trees that
dominate symbolic-execution time, whereas tests already run under ASan, UBSan,
and TSan and production headers are analyzed through `csrc/` and `bindings/`.
