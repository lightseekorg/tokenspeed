# Performance checks

Use the CPU benchmarks in `benchmarks/cpp/` for changes to indexing, load
planning, read scheduling, buffer management, transfer routing and control frames.

## Continuous integration

Pull requests and pushes to `main` that change `tokenspeed-futuretensor/` run lint,
Catch2 with ASan + UBSan and TSan in separate jobs, and CPU benchmarks.
The benchmarks compare the PR base and head or the tips of `main` before and
after the push.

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

## Extract checkpoint layouts

From `tokenspeed-futuretensor/`, set `HF_ID` to a public Hugging Face model ID
and run the following with Python 3.11 or later. No GPU or model code is required.

```sh
python3 benchmarks/checkpoint_shapes.py "$HF_ID" --output layout.json
```

We generated checkpoint layouts with the following `HF_ID` values.

- `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- `nvidia/DeepSeek-V4.1-Flash-NVFP4`
- `MiniMaxAI/MiniMax-M3.1-Flash`
- `thinkingmachines/Inkling-NVFP4`
- `moonshotai/Kimi-K2.7-Code`
- `nvidia/Kimi-K3.1-Pro-NVFP4`

The script resolves `--revision` (default `main`) to a commit and records it in
the JSON. It reads the shard index and requests only the safetensors headers.
Pass `--ranks 4 8` to record benchmark world sizes instead of the default
single rank. Repeat `--attention-tp WORLD TP` for each attention group size.

A file's `loads` lists the benchmark passes that receive the shard before
tensor filtering. For DeepSeek V4.1 and Inkling both passes receive every
main shard, even if the drafter selects no tensors from it. This field
does not predict which shards the runtime opens after index pruning.

Each file lists runs in storage order as `[bytes, dtype, count, roles]`.
Adjacent repeated blocks use `{"repeat": N, "runs": [...]}`. Standard model
shards are target inputs (`t`). Bundled DSpark shards, including the root
`mtp.safetensors` of Inkling 2, use `d` for drafter inputs. DeepSeek V4.1 and Inkling
also mark shared MTP inputs with `td`.
DeepSeek Engram tables use `r` and append the byte width of a row.

This describes tensor layout. To use the C++ read-plan simulator, expand
the runs and assign target ranks to each tensor or row partition first.

## Single-host NVMe reads

From `tokenspeed-futuretensor/`, run on an idle Linux host with four GPUs,
NCCL 2.29 or later with host RMA, and fio with io_uring support. Install this
checkout with `python -m pip install .`. Each of `--bf16`, `--fp8` and
`--nvfp4` must be a checkpoint directory on the same local block device
containing `model.safetensors.index.json` with `weight_map` and
`metadata.total_size`, which is compared with the loaded bytes. Each GPU needs
room for a full replica and the loader buffers.

```sh
torchrun --standalone --nproc-per-node=4 benchmarks/nvme.py \
  --bf16 "$BF16" --fp8 "$FP8" --nvfp4 "$NVFP4" --repeats 3
```

Each repeat starts with a new read-only direct fio measurement on the largest
BF16 shards. The first JSON line of the repeat reports the rates. Each reader
uses a distinct shard at queue depth 32, so the reader count is capped by the
number of BF16 shards and each distinct reader count and block size runs once.
The sweep requests 1 MiB reads with one, two and four readers, then 8 MiB reads
with four readers. Each sample runs for five seconds after one second of warmup.
The fastest sample is a measured reference for this volume. Percentages can
exceed 100%.

The next lines cover the nine combinations serially. Each active rank keeps
all tensors from `safe_open` on its GPU and checks names and total bytes against
the index. The URING backend uses direct I/O. Timings exclude process group
setup and start with the first constructor. The last rank to finish each
stage sets the boundary for planning, opening, iteration and synchronized
close. Native timers overlap these stages.

- `disk_GBps` and `fio_pct` use the block device's read counter over the full
  load. Unrelated I/O on the same device affects this measurement.
- `pipeline_GBps` and `pipeline_fio_pct` use the sum of loader read bytes from
  first context entry through last delivery. Reads overlap opening and GPU
  transfers. Alignment can increase reads beyond the single-copy payload.
  Bytes sent between GPUs are reported separately.
