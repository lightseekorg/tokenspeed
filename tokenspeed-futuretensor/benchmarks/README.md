# Performance checks

Use the CPU benchmarks in `benchmarks/cpp/` for changes to indexing, load
planning, read scheduling, buffer management, transfer routing and control frames.

## Pull requests

Pull requests touching `tokenspeed-futuretensor/` run lint, Catch2 with ASan + UBSan
and TSan in separate jobs, and a CPU comparison of the PR base and head.
The benchmark summary reports a simulated four-rank read plan and the median
of ten Google Benchmark samples per revision. Positive time deltas mean slower
execution. Timings on shared runners are informational. A failed benchmark or
incomplete sample set fails the job.

To reproduce the summary, pass the two Release build directories to
`python3 benchmarks/compare.py build-base build-head`. Build both
`futuretensor_benchmarks` and `futuretensor_read_plan_simulation` in each.

## Compare two revisions

Use the same benchmark sources, compiler and Release flags in both worktrees.
If the older revision predates these benchmarks, copy `benchmarks/cpp/` and
`tests/cpp/loader/load_plan_test_helpers.h` and apply the benchmark CMake changes
to that worktree first. Keep its `src/` unchanged.

Run the following from each worktree on the same idle machine. Set `result`
to a different JSON filename for each run.

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DFUTURETENSOR_BUILD_BENCHMARKS=ON
cmake --build build-bench --target futuretensor_benchmarks --parallel
result=baseline.json
build-bench/futuretensor_benchmarks \
  --benchmark_repetitions=10 --benchmark_enable_random_interleaving=true \
  --benchmark_min_time=0.1s --benchmark_out_format=json --benchmark_out="$result"
```

For a focused check, pass the same filter to both runs, such as
`--benchmark_filter='BM_(SelectParts|TargetedSizes)'`. Keep the CPU affinity
fixed and repeat the comparison in reverse order to check for drift.

With both JSON files in one directory, use Google Benchmark's comparison tool
from the build tree. Install its dependencies in a virtual environment.

```sh
tools=build-bench/_deps/googlebenchmark-src/tools
python -m pip install -r "$tools/requirements.txt"
python "$tools/compare.py" -a benchmarks baseline.json candidate.json
```

Positive time deltas mean slower execution. Check for skipped or failed cases
in each run. Compare medians with the variation between repeated baseline runs.
Investigate reproducible slowdowns before merging.

## What is timed

- `ReadWarmIndex` reads and parses a generated file from the page cache.
  It measures wall time including reader threads. Other cases use CPU time.
- Selection and sizing arguments are percentages. Sparse and dense masks use
  the same deterministic input. Plan construction and coalescing are timed separately.
- Read assignment and scheduling include construction and draining. Completions
  are simulated. The pin and device benchmarks measure bookkeeping only.
- Transfer arguments count ranks per full traversal. Control frame arguments
  count tail words. The decoder allocates the tail without sending its contents.
- `ControlPortPut` measures one put request and reply through two in-memory
  channels on one thread. A promise stands in for transfer completion. The
  measurement excludes TCP, GPU work, reactor polling and thread contention.
