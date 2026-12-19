# CPU benchmarks

## Admission with a full prefix cache

`tokenspeed_scheduler_full_cache_benchmark` measures a batch of long requests
against a full cache using the real C++ scheduler, prefix matcher, boundary
tree, eviction planner, and allocator. It allocates CPU metadata only: no GPU,
model weights, or KV payload is needed.

Build in Release mode, with the scheduler build dependencies installed in your
Python environment (`nanobind` and `tokenspeed-spdlog`):

```bash
cmake -S tokenspeed-scheduler -B tokenspeed-scheduler/build/full-cache \
  -DCMAKE_BUILD_TYPE=Release \
  -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON \
  -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF
cmake --build tokenspeed-scheduler/build/full-cache \
  --target tokenspeed_scheduler_full_cache_benchmark -j 8
```

All workload arguments are explicit, in this order:

```text
POOL_PAGES PAGE_SIZE REQUEST_TOKENS BATCH_SIZE HIT_PERCENT WARMUPS REPEATS
```

For 200 GiB at 890 bytes per token, 64-token pages give
`floor(200 * 1024^3 / (890 * 64)) = 3,770,160` usable pages, representing
241,290,240 cached tokens. The scheduler's separate null page is not counted
as usable capacity. To measure 16 requests of 128 Ki tokens at four prefix hit
fractions, with five warmups and 34 measured batches per fraction:

```bash
for hit in 0 30 60 90; do
  taskset -c 2 tokenspeed-scheduler/build/full-cache/tokenspeed_scheduler_full_cache_benchmark \
    3770160 64 131072 16 "$hit" 5 34
done > full-cache-results.jsonl
```

Choose an available, otherwise idle CPU for `taskset`. Each invocation emits
one JSON object containing all samples, median, p95, minimum, and maximum,
for both elapsed time and thread CPU time. Timings are **milliseconds per
whole batch**, not per request. Setup progress goes to stderr. Report the
CPU, compiler, Release build, source revision, affinity, and repeat count with
results. Several GiB of RAM are needed for millions of real cache entries;
the reported 200 GiB describes the represented KV payload, not benchmark RSS.

The workload fixes the following geometry and policies:

- One full-history cache group, one physical page per prefix page, no L2/L3,
  no snapshots, no speculation, no overlap, FIFO request order, and the fused
  engine role.
- The cache contains independent histories of `REQUEST_TOKENS` tokens, plus
  one shorter history if needed. Every page has its real chained SHA-256
  digest and boundary-tree node, published through
  `CacheCoordinator::CacheCompletedBlocks`. Token IDs are deterministic
  synthetic integers; histories share no prefix.
- Each query shares the requested fraction with a different recent history,
  then diverges. The fraction is a token-prefix fraction **within every
  request**, rounded down to a full page, rather than the percentage of
  requests hitting. Actual matched token counts are included in the output.
- Every sample begins with zero empty pages, every usable page in the prefix
  index, and no active requests. All batch requests retain their pages until
  the final admission. The token budget allows every unmatched prompt to
  complete in the same plan. Each request declares one output token, and
  admission also reserves one page for its first decode token.
- Between samples, query resources are released without publishing query KV,
  and evicted historical suffixes are restored outside the timed region.
  Real cache contents and chain lengths are restored; access epochs advance.
  Warmups exercise the same workload. This is a repeated workload, not a
  measurement with flushed CPU caches.

Two measurements run separately against this workload:

| JSON field | Measured work |
| --- | --- |
| `hash` | Hash all prompt pages, as the scheduler's lazy prompt hashing does |
| `prepare_keys` | Expand candidate hashes into cache-group keys |
| `prefix_probe` | `ProbePromptPrefix` with prepared hashes and keys |
| `admit_including_eviction` | `Admit`: victim selection, eviction, hit acquisition, and fresh-page allocation |
| `submit_requests` | Submit the batch to the real scheduler |
| `next_execution_plan` | One real plan build, including hashing, probing, admission, and forward-batch construction |

The phase timings sum each request's call over the batch. `Admit` is one
transaction, so its timing includes eviction and allocation; it is not a
measurement of deletion alone. `next_execution_plan` is independently timed,
not reconstructed by adding the phase medians. Request submission is reported
separately. Filling, validation, query cleanup, and restoring the full cache
are excluded. Checks enforce the expected hits, fresh pages, evictions, and
all requests completing prefill in one plan.

The small-scale `FullCacheBenchmark.*` unit tests also check that every
historical prefix remains fully matchable after restoration and that the
boundary tree agrees with the prefix index.


The optional final argument `lifecycle` measures a real two-token generation:
submission, first plan, prompt result, publication/first decode plan, final
result plus finish, and cleanup plan. `events` runs the same lifecycle with
KV events enabled and times draining them separately. Query suffixes (including
any final tail) are evicted outside timing, then all missing historical prefixes
are restored. The number of newly indexed prompt pages excludes the decode
reserve and already cached hits. Both variants validate full restoration before
every sample. Original seven-argument invocations retain the first-plan workload.


An optional argument after the mode selects `sequential` (the default) or
`shuffled` physical layout. Shuffling acquires all physical slots and returns
them in a deterministic shuffled order before filling the cache. Publication
order, prompt tokens, cache capacity and target hits are unchanged; only
physical placement changes. Setup and this permutation are outside timing.

For acceptance, alternate baseline/candidate processes at least three times
per hit rate and mode (three groups of 34 samples give 102 per revision).
Aggregate raw samples for wall and thread-CPU P50/P95; sum corresponding
lifecycle sample rows to compute total API cost. Do not sum phase medians.
Record process maximum RSS separately (for example `/usr/bin/time -v`) and
retain commands, binary hashes and machine load. Measure startup with zero
warmups separately; do not mix it into the steady-state distribution. Run
`first`, `lifecycle`, and `events` on the same CPU sequentially.

`../record_lifecycle_trace.py` records public plans, token arrays, page tables,
cache statistics and events through deterministic request/result sequences,
including aborts, delayed cache acknowledgements, Host stores, State, packing,
sharding, replay and forced retraction. Build an isolated native extension for
each revision with its matching headers/core, run the driver with `--module-dir`
and `--output`, and compare the parsed JSON. This complements the C++ and
Python behavioral suites; it does not expose or depend on hash-slot order.

## Admission into an aged cache

`tokenspeed_scheduler_aged_cache_benchmark` measures one prefill chunk's
admission into a full Device cache whose LCM parents hold entries of many
access epochs, the state a long-running server reaches. Build it like the
full-cache benchmark (target `tokenspeed_scheduler_aged_cache_benchmark`); its
arguments are

```text
PARENTS plain|dspark PREFIX_GRANULARITY HISTORY_TOKENS AGE_ROUNDS EVICT_PERCENT CHUNK_TOKENS WARMUPS REPEATS
```

- The geometry is DeepSeek V4.1 Flash's four cache groups, packed without
  (`plain`) or with (`dspark`) DSpark (`deepseek_v41_geometry.py`): two cached
  global groups beside the replayable SWA and compressor-tail windows, which
  cache nothing, so a chunk's admission needs empty parents.
- Fresh `HISTORY_TOKENS`-token histories are published into the cached groups
  until the next would need eviction. Each of `AGE_ROUNDS` rounds evicts
  `EVICT_PERCENT` of the cached blocks at random and fills up again; hole-first
  placement puts the newer histories beside the older entries.
- Each sample admits the first `CHUNK_TOKENS` chunk of a fresh prompt in every
  group (`admit_including_eviction`), then releases its blocks unpublished and
  refills the cache outside timing.

For example, 43,231 parents with DSpark packing and 256-token pages:

```bash
taskset -c 2 tokenspeed-scheduler/build/full-cache/tokenspeed_scheduler_aged_cache_benchmark \
  43231 dspark 256 32768 3 25 16384 1 20
```

## Decode rounds with long contexts

`tokenspeed_scheduler_decode_rounds_benchmark` measures the steady state of a
decode server: a batch of long-context requests that all decode in every
round, each accepting `DECODE_TOKENS` tokens per round (the verify width) so
that the block tables keep growing. Build it like the full-cache benchmark
(target `tokenspeed_scheduler_decode_rounds_benchmark`); its arguments are

```text
PAGE_SIZE CONTEXT_TOKENS REQUESTS DECODE_TOKENS WARMUP_ROUNDS ROUNDS
```

Request `i`'s prompt is `CONTEXT_TOKENS + i % PAGE_SIZE` tokens, so requests
cross page boundaries in different rounds. Admission reserves part of each
request's generation budget up front, and a table grows only once decode has
used that reserve: setup prefills every prompt in one plan and decodes,
unmeasured, until the tables start to grow. The output reports thread-CPU and
wall time of each round's `NextExecutionPlan` (`plan`) and of applying its
results (`advance`). The cost of a round's admission should not depend on the
context length; building the forward batch copies every request's page table
and does.

## Host L2 summary queries and mutations

`tokenspeed_scheduler_host_stats_benchmark` populates a real `Scheduler` Host L2
pool across `NUM_GROUPS` cache groups outside the measured region, retains
`PINNED_ENTRIES` references across the groups, and measures either the four Host
capacity summary getters (`HostPoolTotalBlocks`, `HostPoolFreeBlocks`,
`HostPoolCachedBlocks`, `HostPoolPinnedBlocks`) inside `RunQueryStep` or a
write-side mutation cycle (pin/unpin, `CacheHostBlock`, `Relocate`, and eviction
on group 0) inside `RunMutationStep`. Build it like the full-cache benchmark
(target `tokenspeed_scheduler_host_stats_benchmark`); its arguments are

```text
ENTRIES_PER_GROUP NUM_GROUPS PINNED_ENTRIES OPS_PER_SAMPLE WARMUPS REPEATS query|mutations
```

Every sample checks that all four Host summary counts match the populated state,
so missed calls or counter drift fail the run.

## Waiting queue scaling

`tokenspeed_scheduler_waiting_queue_benchmark` prefills `ACTIVE_REQUESTS`
decoding requests and queues `WAITING_REQUESTS` disjoint `Submitted` prompts
behind them, then measures steady-state decode rounds (`NextExecutionPlan` and
`Advance`). Build target `tokenspeed_scheduler_waiting_queue_benchmark`; its
arguments are

```text
ACTIVE_REQUESTS WAITING_REQUESTS CONTEXT_TOKENS DECODE_TOKENS WARMUPS ROUNDS full_slots|kv_full
```

`full_slots` occupies all `max_batch_size` slots with active decodes (verifying
queued prompts neither trigger `CacheCoordinator::Admit` nor cause superlinear
planning cost). `kv_full` leaves open request slots while pinning all remaining
Device pages so queued prompts hit sustained KV capacity rejection.

## Prefix hit reacquisition and all-pinned rejection

`tokenspeed_scheduler_hit_and_pinned_benchmark` populates a write-back fused
scheduler with `BRANCHES` disjoint chains of `PAGES_PER_BRANCH` pages mirrored
on Device and local Host L2. Build target
`tokenspeed_scheduler_hit_and_pinned_benchmark`; its arguments are

```text
BRANCHES PAGES_PER_BRANCH QUERY_PAGES OPS_PER_SAMPLE WARMUPS REPEATS hit_reacquire|all_pinned_reject
```

`hit_reacquire` frees setup handles and repeatedly probes, admits, and releases
100% Device prefix hits (exercising Device touch and paired Host recency refresh
with zero evictions). `all_pinned_reject` keeps every setup handle alive so 100%
of Device capacity is pinned, then measures steady-state rejected admissions to
guard O(groups) all-pinned short-circuiting.

## CI performance guard

`.github/workflows/scheduler-perf-guard.yml` runs on every change to the
scheduler. It builds the base revision and the candidate in the same source
directory and compares them with `test/ci_system/scheduler_perf_guard.py`:

- `instructions` counts, under Callgrind, the instructions executed inside the
  scheduler's API calls (`SubmitRequests`, `NextExecutionPlan`, `Advance`) and
  inside `CacheCoordinator::Admit` on reduced full-cache, decode, and
  waiting-queue workloads; inside `HostStatsWorkload::RunQueryStep` (with an
  inclusive check on `HostCache::NumPinnedHostCachedBlocks`) and
  `HostStatsWorkload::RunMutationStep` (including `HostCache::CacheHostBlock`)
  for Host L2 summaries and writes; inside `AgedCacheWorkload::RunAdmitStep`
  (checking `CacheCoordinator::Admit`) on multi-group packed aged caches; and
  inside `HitAndPinnedWorkload::RunHitReacquireStep` and
  `HitAndPinnedWorkload::RunAllPinnedRejectStep` (each collecting the whole
  step plus an inclusive check on `CacheCoordinator::Admit`) on write-back
  mirrored caches.
  Each case runs twice with different sample counts and takes the difference,
  which cancels setup. The counts are exact, so a change of more than 2% fails
  the job. Scaling checks also fail it when the candidate breaks them and the
  base did not (including on a new benchmark's first run): a full-cache
  admission must not cost more in a 4x larger cache, a decode round's admission
  must not cost more with 8x longer contexts, Host summary queries must stay
  O(1) across 4x more Host L2 entries (and scale at most linearly with cache
  group count), Host write-side mutations must not regress to scanning the Host
  index, queued prompts must not trigger `Admit` or superlinear planning when
  request slots are full, multi-group packed eviction in an aged cache must
  stay bounded as parent count grows 4x, mirrored prefix-hit reacquisition
  (both `Admit` and the full probe/admit/release step) must not scale with
  total cache size, and steady-state all-pinned rejection must not scan pinned
  entries.
- `timing` runs the full-size workloads (full cache with and without KV events,
  256 x 128K-token decode, and 64K-entry Host summary queries) in alternating
  base and candidate processes and reports thread-CPU medians. It sees memory
  effects that instruction counts miss, such as cache misses and prefetching,
  but CI machines are shared and noisy, so it only reports; confirm a reported
  regression locally.

Every pull request starts the workflow; one that changes no scheduler path
skips its jobs, which then pass, so `Instruction counts` can be a required
check. A change that is meant to cost more (new work for a feature) shows up
as an instruction regression: explain it in the pull request. To run the guard
locally, build both revisions' benchmarks and pass their directories:

```bash
python3 test/ci_system/scheduler_perf_guard.py instructions \
  --base BASE_BIN_DIR --candidate CANDIDATE_BIN_DIR --output perf-guard \
  --valgrind valgrind --callgrind-annotate callgrind_annotate --nm nm
python3 test/ci_system/scheduler_perf_guard.py timing \
  --base BASE_BIN_DIR --candidate CANDIDATE_BIN_DIR --output perf-guard \
  --rounds 3 --cpu 2
```

# C++ include dependencies

Run `python3 tokenspeed-scheduler/tests/check_cpp_architecture.py` from the
repository root to check direct quoted includes under `csrc/`. The pre-commit
hook uses the same command. Existing reverse dependencies are recorded in
`tests/cpp_architecture_baseline.json` by source and target. Stale baseline
entries fail the check so removed dependencies stay removed; rerun with
`--update-baseline` and verify that the diff only removes the intended
exception.

# Sanitizer builds

`TOKENSPEED_SCHEDULER_SANITIZE` lists sanitizers to build the core library
with, and with it every test, benchmark and binding that links the core. It is
empty, meaning no sanitizer, by default.

CI (`.github/workflows/scheduler-cpp-test.yml`) runs the whole C++ suite three
ways on every change to the scheduler:

| Job | Build | Fails on |
|---|---|---|
| `gcc` | default flags, `TOKENSPEED_SCHEDULER_WARNINGS_AS_ERRORS=ON` | any test failure, any compiler warning (see below) |
| `asan-ubsan` | `-O1 -g1`, `address;undefined` | AddressSanitizer, LeakSanitizer and UBSan reports |
| `tsan` | `-O1 -g1`, `thread` | ThreadSanitizer reports (data races, lock-order inversions, races on freed memory) |

The sanitized jobs build without `NDEBUG`, so the debug-only invariant checks
run too. To reproduce the `asan-ubsan` job locally:

```bash
cmake -S tokenspeed-scheduler -B tokenspeed-scheduler/build/asan \
  -G Ninja -DCMAKE_CXX_FLAGS="-O1 -g1" \
  -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON \
  -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF \
  "-DTOKENSPEED_SCHEDULER_SANITIZE=address;undefined"
cmake --build tokenspeed-scheduler/build/asan --target tokenspeed_scheduler_tests
cd tokenspeed-scheduler/build/asan
ASAN_OPTIONS=detect_leaks=1:detect_stack_use_after_return=1:check_initialization_order=1:strict_init_order=1:strict_string_checks=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --output-on-failure -j 8
```

and the `tsan` job:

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

ASan stops at its first report and LeakSanitizer reports leaks at exit; UBSan
only prints its reports unless `halt_on_error=1` is set. The compiler's
sanitizer runtime libraries must be installed. When the environment sets
`LD_PRELOAD`, ASan refuses to start because its runtime does not come first:
run the tests with the compiler's `libasan` first in `LD_PRELOAD`. The tests
are listed when CTest runs (`gtest_discover_tests(... DISCOVERY_MODE
PRE_TEST)`), so the build itself never runs a sanitized binary.

GCC 13's ThreadSanitizer aborts at startup with `FATAL: ThreadSanitizer:
unexpected memory mapping` on kernels with 32 bits of mmap randomization
(`vm.mmap_rnd_bits`), as on recent Ubuntu. `setarch -R` disables address-space
randomization for the run without root; CI lowers `vm.mmap_rnd_bits` to 28
instead.

`FixedSlotResource.FreeSlotsArePoisonedUntilHandedOut` runs only in an ASan
build and is skipped otherwise. `cache/core/fixed_slot_resource.h` detects ASan
from the compiler (`__SANITIZE_ADDRESS__`, or Clang's
`__has_feature(address_sanitizer)`) and then poisons every free pooled slot
with `__asan_poison_memory_region`: the slot's memory stays allocated, yet ASan
reports a read through a stale pointer to the freed node. The test checks with
`__asan_address_is_poisoned` that freed slots are poisoned and handed-out slots
are not. Make sure the run reports it as passed, not skipped.

# Compiler warnings

The scheduler's own targets (the core library, the tests, the benchmarks and
the Python extension; not GoogleTest or nanobind) build with `-Wall -Wextra
-Wno-missing-field-initializers`: designated initializers that leave members at
their defaults are idiomatic here. `TOKENSPEED_SCHEDULER_WARNINGS_AS_ERRORS=ON`
adds `-Werror`. Under GCC it keeps reporting, without failing on, the
flow-sensitive warnings that misfire inside libstdc++ at `-O2`
(`maybe-uninitialized`, `free-nonheap-object`, `array-bounds`,
`stringop-overflow`) and GCC 13's `dangling-reference`.

## Scheduler clang-tidy plugin (`tokenspeed-*`)

The scheduler C++ lint job builds `scheduler_tidy.so` from
`tokenspeed-scheduler/tests/clang_tidy/` and loads its `tokenspeed-*` checks
into the existing clang-tidy pass.

- `tokenspeed-ceil-div`: in `tokenspeed-scheduler/csrc/`, use `CeilDiv(n, d)`
  from `utils.h` for a non-negative count and positive divisor. The check flags
  built-in integer division shaped like `(n + d - 1) / d` or `(n + (d - 1)) / d`,
  including swapped addends, macro expansions and instantiated templates. It
  compares operand trees, ignores range-preserving integer casts, and skips
  potentially side-effecting divisors and the helper itself. It does not prove
  arithmetic bounds or rewrite code.
- `tokenspeed-widen-before-multiply`: in `tokenspeed-scheduler/csrc/` and
  `tokenspeed-scheduler/bindings/`, flags non-constant 32-bit (or narrower)
  integer multiplications whose result is explicitly or implicitly widened to a
  wider integer type (including `CheckedInt32(a * b)`, `static_cast<int64_t>(a * b)`,
  `int64_t{a * b}`, container indexing, and pointer arithmetic/subscripts).
  Widen a factor before multiplying.
- `tokenspeed-implicit-narrowing`: in `tokenspeed-scheduler/csrc/` and
  `tokenspeed-scheduler/bindings/`, flags implicit integer narrowing from wider
  than 32 bits to 32 bits or narrower (including narrowing compound assignments,
  skipping compile-time constants proven to fit in the target range). Validate
  the value against the destination range before casting (use `CheckedInt32`
  for signed 32-bit destinations with `int64_t`-representable inputs).

Use the helper script from the repository root to build/cache
`tokenspeed-scheduler/build/scheduler_tidy.so`, run the FileCheck fixtures, or
check changed files locally (requires matching Clang/LLVM dev packages and a
configured `tokenspeed-scheduler/build/compile_commands.json`; set `LLVM_CONFIG`
if multiple LLVM versions are installed):

```bash
# Build/cache the plugin and run FileCheck fixtures:
python3 tokenspeed-scheduler/tests/clang_tidy/run.py --test

# Check changed scheduler C++ files against HEAD (or --base origin/main):
python3 tokenspeed-scheduler/tests/clang_tidy/run.py --changed

# Check specific files (add --all-checks to run the full .clang-tidy suite):
python3 tokenspeed-scheduler/tests/clang_tidy/run.py \
  tokenspeed-scheduler/csrc/scheduler/scheduler.cpp
```
