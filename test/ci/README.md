# CI task specs

`test/ci/` is the source of truth for CI task declarations consumed by
`test/ci_system/pipeline.py`.

Current trigger values:

- `per-commit`: pull requests and pushes to `main`
- `post-submit`: pushes to `main` only
- `manual`
- `nightly`
- `debug`
- `slurm`

Supported task types:

- `ut`
- `eval`
- `perf`

Task types that start a server (`eval`, `perf`) run with
`TOKENSPEED_JIT_COMPILE_CHECK=error` unless the task's `env` sets it: a
compile-time kernel parameter that keeps taking new values after startup
(a per-batch `tl.constexpr` or static CuTe DSL dimension), a call site that
keeps recompiling specializations a kernel already has, or a direct
`@cute.jit` call after startup fails the run. The server log names the kernel,
the cause, and the launching call site. They also run with
`TOKENSPEED_DATA_PLANE_SYNC_DEBUG=error`, which no task may change
(validation rejects a task or `runner.env` that sets it): a host
synchronization on the forward thread's per-round path after startup fails
the run, and the server log names its Python location.

Currently configured task directories:

- `eval`
- `perf`
- `ut`

Every task declares one `workflow_stage`:

- `import-check` for MI350 adapter import and dispatch checks after gfx1250
  implementation changes, and MI450 checks after gfx950 implementation changes
- `unit-test` for kernel and runtime tests
- `kernel-benchmark` for registration-level kernel performance tests
- `model-test` for model evaluation and performance tests

MiniMax M3.1 model and fused-indexer tests register in the shared `runtime-1gpu`
suite. Existing `ut-tokenspeed-kernel` and `ut-tokenspeed-kernel-part-amd-ops`
tasks cover expert conversion and the in-tree Gluon provider; no separate
MiniMax unit-test job is needed. The post-submit and manual
`eval-minimax-m3.1-mxfp8-nvfp4-gsm8k-amd` task serves the target at TP4 on
`amd-mi350-4gpu` and evaluates the complete GSM8K test split with EvalScope
1.11.1, four-shot prompts and greedy decoding. It uses `--moe-backend gluon`
with the shared ROCm setup; no AITER/FlyDSL install is needed. The accuracy
floor stays at 0.95. Its prior AITER baseline on MI350X scored 1275/1319
(96.664%), which leaves 1.66 percentage points of margin; scores from a
different evaluator are not calibration evidence for this task. With four KV
heads, TP4 gives each rank one KV head, so the eval does not reach the KV- and
index-head replication that larger TP sizes use; the sharding tests in
`test/runtime/test_minimax_m3_fused_qkv_indexer.py` cover that path. MiniMax
has no AMD performance gate: the MI355X pools that run performance jobs offer
1- and 8-GPU runners only, and a TP4 gate would leave half of an 8-GPU runner
idle.

Only AMD workflows run the `import-check` stage, so its tasks must use AMD
runner labels. Validation rejects other runner labels for that stage.

The NVIDIA B200 Tests and AMD Tests workflows run unit tests before model
tests. AMD kernel benchmarks run in the separate AMD Kernel Benchmark workflow,
concurrently with unit tests. Matrix entries within
each stage run in parallel. The workflow treats a stage with no matching tasks
as satisfied.

Pull requests and manual runs start each hardware workflow on its own. Pushes
to `main` start the `Main Tests` workflow instead, which calls AMD MI350 Tests,
AMD MI450 Tests, AMD Kernel Benchmark, NVIDIA B200 Tests, NVIDIA GB200 Tests,
NVIDIA GB300 Tests, and Ascend NPU Tests on the same commit. The next `main`
commit waits until all of them finish, and only the newest waiting commit is
kept, so every tested `main` commit has results from every hardware group.

NVIDIA kernel unit tests are split by path to keep individual jobs around
30 minutes including setup; compilation caches and hardware affect actual time:

| Task suffix | Coverage |
| --- | --- |
| `part-i` | Core tests, NVIDIA third-party tests, and portable DSV4.1 attention |
| `part-ii` | Remaining portable `test/ops/` tests |
| `part-iii` | NVIDIA `ops/attention/` and `ops/moe/` |
| `part-iv` | NVIDIA `ops/test_qsa*.py` and `ops/test_gdn*.py` |
| `part-v` | Remaining NVIDIA `ops/` tests |

Parts ii–v run their test files in four pytest-xdist workers that share the
GPU (`-n 4`). The `--dist loadfile` option keeps each file's tests in one
worker.
Numerics, TRT-LLM communication, and CUDA suites keep separate processes.

Part iii runs the CuTe KDA prefill files that compare FlashInfer's chain bit
for bit (`test_cutedsl_kda_segment_prefill.py`,
`test_kda_prefill_native_layout.py`) after the shared run, with the GPU to
themselves. On SM100 and SM103 that chain occasionally writes a wrong 16-token
output chunk when other GPU work runs at the same time. The other xdist workers
make this incorrect output far more likely.

`ut-tokenspeed-kernel-post-submit` retains the non-FP8 GEMM autotune capacity
test on pushes to `main` only. The five partitions plus post-submit cover the
kernel suite once. New files enter the corresponding remainder partition.

On AMD runners, `ut-tokenspeed-kernel-part-amd-monokernel` runs
`test/amd/gfx950/ops/monokernel/` and `ut-tokenspeed-kernel-part-amd-ops` runs
`test/ops/`. `ut-tokenspeed-kernel` runs the rest, preserving its separate
numerics, TRT-LLM communication, and CUDA processes. As in parts ii–v, the
`test/ops/` files and the single-GPU `test/amd/` files run in four
pytest-xdist workers that share the GPU. The monokernel tests, whose
persistent launches need all their workgroups resident at once, the Iris
tests, whose mock ranks spin on each other's flags, and the hipBLASLt tuning
tests run without other workers. The AMD kernel tasks install the kernel
packages only (`install_kernel_deps_rocm.sh`), without building the engine.

All runners split the `runtime-1gpu` suite across `ut-runtime-1gpu-part-i` and
`ut-runtime-1gpu-part-ii`, which balance test files by their registered
`est_time` (`run_ci_suite.py --auto-partition-*`). The suite starts one `pytest`
process per file, so per-file startup is a large share of its time, and
running it in one job takes longer than the kernel unit tests.

`run_ci_suite.py --max-parallel-files N` runs up to `N` of those processes at
once on the task's GPUs. A file that reads device-wide free memory, starts an
engine (which sizes its cache from that memory and binds default ports), or
asserts on timing registers `exclusive_gpu="<reason>"` and runs alone, before
the shared files. A pre-commit check requires it for runtime tests that call
`mem_get_info(` or start an engine through `WireDriver` or `RTRunner`. Files
registering the same `exclusive_group` run one at a time, each next to other
files; tests that start multi-process groups use `"process-groups"`, since two
of them sharing the GPUs can cross rendezvous ports or time out a collective,
and a pre-commit check requires it of them. Such files run their cases on
ranks kept for the whole file (`RankWorkers` in
`test/runtime/rank_workers_test_utils.py`): a new rank process spends seconds
on imports and on compiling every kernel a case launches.
`--runner-max-parallel-files PATTERN=N,...` sets the limit on runners whose
`CI_RUNNER_LABEL` matches: `runtime-1gpu` runs 16 files on the Slurm nodes
that host packed tasks, whose CPUs and host memory carry them, and
`runtime-2gpu` runs serially on AMD, where concurrent two-rank tests have hung
in Iris initialization.

Each file's process, and every process it starts, gets `OMP_NUM_THREADS` set to
`TEST_FILE_CPU_THREADS` (`test/ci_system/ci_utils.py`) unless the runner's
environment sets it. PyTorch otherwise starts an intra-op thread per host core,
and the small CPU tensor ops that runtime tests build fixtures and checkpoints
from spend most of their time waking those threads, more so when files run side
by side on a busy host.

The Ergo accuracy tasks evaluate all 1,319 questions in the GSM8K test split
using four examples, greedy non-thinking generation, and a 1,024-token output
limit. Both MXFP4 tasks run by manual dispatch on eight B200s. For BF16, Slurm
Dispatch runs the target with or without DSpark on four nodes with four GB200
GPUs each. Select the
`slurm` trigger and the `slurm-gb200-4node-4gpu` runner. Each task saves the
predictions, per-question reviews, and score under
`.ci-artifacts/published/evalscope-results`.

The Qwen3.5 FP8 DeepEP correctness task runs GSM8K on four GB200 GPUs with
attention TP2, attention DP2, and MoE EP4. DeepEP `auto` mode exercises its
normal path during prefill and low-latency path during decode, and the task
uses the bounded non-thinking chat template for CI stability. The task requires
a score of at least 0.90. After installation, it imports `tokenspeed_kernel` on
GPU before launching the model, so incompatible native wheels fail at the
installation stage. The task keeps this GPU check outside the general
installer, which also runs during image builds without GPU access.

The Qwen3.8 Flash Next FP8 correctness task runs GSM8K on two GB200 GPUs with
tensor parallelism 2 and three-step MTP. It keeps KVStore enabled and uses the
bounded non-thinking chat template for CI stability. The task requires a score
of at least 0.96.

The AMD variant runs the AMD Quark MXFP4 checkpoint the same way, but on one
MI35x GPU. Its MTP layer is BF16 in the checkpoint, so the draft model runs
unquantized.

The Qwen3.8 Flash Next MXFP4 monokernel task serves the same checkpoint on
one GPU with `--decode-monokernel` and three-step MTP. It sends the first
128 GSM8K test questions one at a time
(`test/single_request_benchmark/gsm8k_decode.py`). Every decode step then has
one request, so the decode monokernel serves every step. The batched GSM8K
eval runs more than four token rows per step, so it keeps the regular path.
One server start gates two things. The benchmark exits with status 1 when
accuracy is below 0.88. `perf_reference` gates the per-request decode rate,
which leaves out time to first token. The reference comes from main runs on
the 2-GPU MI35x runners and sits just below the latest of them, with a threshold of 0.95.
A failure blocks the pull request. The benchmark
writes per-request records under
`.ci-artifacts/published/gsm8k-single-request`.

EAGLE-4 serving has no model task. The runtime test
`test/runtime/models/test_eagle4_serving_dummy.py` (suite `runtime-1gpu`)
serves the Qwen3.8-27B and Qwen3.8-27B-EAGLE4 configs, shrunk and with dummy
weights, so it downloads nothing. It covers a static chain (top-k 1, 7 steps,
8 draft tokens, a forced acceptance length of 4 so rounds commit several draft
tokens), a static tree (top-k 4, 5 steps, 16 draft tokens) and
EAGLE-Harness (`--speculative-exec-mode 0`, top-k 4, 12 steps, 16 draft tokens,
on synthetic cost data), and fails when an engine does not start or a request
does not finish through speculative verify rounds.

The long-context performance report accepts both current EvalScope metrics
(`Avg TPOT (ms)`, `Avg Decoded Tok/Iter`) and their older names. Missing or
invalid TPOT fails collection instead of producing a zero-throughput report.
Unavailable acceptance metrics appear as `N/A` (empty CSV cells). An aggregate
is unavailable if any run for that prompt length lacks the metric.

Model performance CSVs support `Throughput (tps/gpu)` and
`Output Throughput (tok/min/gpu)`. The second value in each `perf_reference`
pair uses the throughput column's units and token-counting definition.

Each task expands into one matrix entry per runner label. Add a top-level
`priority` to a task YAML to bias dispatch order. GitHub Actions starts matrix
jobs in include-list order, so `high` entries reach a contended runner pool
before `normal` (the default) and `low`. Tasks that omit `priority` keep their
original ordering.

`priority` accepts either a scalar (applies to every label of the task) or a
per-label mapping (only the listed labels are overridden; every other label
stays at `normal`):

```yaml
# whole task at high
priority: high

# only the b300-1gpu instance drops to low; h100-1gpu / b200-1gpu / ...
# of the same task keep the default normal
priority:
  b300-1gpu: low
```

Typical use: adjust one runner instance without disturbing the same task's
dispatch order on other GPU families. Priority only affects jobs within the
same workflow stage. It does not change dependencies between stages.

`accept_rate_threshold` (eval only) is a number in (0, 1]: the task fails when
the mean speculative accept rate in the server, worker, and eval logs is
lower, or when the logs have none. A draft model that loads wrong keeps the
score, because the target model verifies every token, so `score_threshold`
cannot catch it.

`retries` (eval/perf only) is a non-negative integer: the pipeline restarts the
managed server and reruns later stages that many extra times after a crash or
score miss. Use it for infrastructure flakes (CUDA launch failure, NVLink
barrier timeout, GPU memory-access fault) where a clean second attempt is
cheap relative to a red PR.

The AMD Kimi-K2.5 AIME25, NVIDIA Kimi-K2.5 EAGLE3 AIME25, and B200 GLM-5.2
AIME26 gates write EvalScope results under
`.ci-artifacts/published/evalscope-results`. Their CI artifact upload runs on
both success and failure, including timestamped per-question predictions and
scoring records. When investigating an accuracy miss, compare the responses,
stop reasons, and extracted answers before changing the token limit or
sampling configuration.

The NVIDIA Kimi-K2.5 EAGLE3 AIME25 gate allows `max_tokens=131072` within a
262138-token context. EAGLE3 with one speculative step uses two draft tokens.
Its three overlap spans reserve six positions below the model's 262144-token
limit. A fixed-version diagnostic reproduced a 65536-token truncation. With
the larger budget, the identical generated prefix continued to a correct
answer and stopped naturally at 70332 tokens. This single-question result
motivates the budget. The full 30-question gate still requires 0.93 accuracy
with batch size 16 and greedy sampling. The gate saves EvalScope records under
`.ci-artifacts/published/evalscope-results` on success and failure.

The AMD Kimi-K2.5 AIME25 gate allows `max_tokens=65536`, matching the NVIDIA
Kimi-K2.5 DFlash task. The same question was truncated in both the
[8K run](https://github.com/lightseekorg/tokenspeed/actions/runs/34763795877) and
[16K run](https://github.com/lightseekorg/tokenspeed/actions/runs/34764637152).
With the larger budget, the [64K run](https://github.com/lightseekorg/tokenspeed/actions/runs/34765831078)
completed all four answers correctly with natural stops. The longest used 41181
output tokens. The four questions, batch size four, greedy sampling, EAGLE3
configuration, score threshold of 0.75, and timeouts remain unchanged.

`optional` marks a task or per-label matrix entry as non-blocking.
The pipeline emits optional entries with `matrix.optional: true`, and the PR
workflows map that to GitHub Actions `continue-on-error`.

```yaml
# whole task can fail without blocking the workflow
optional: true

# only the MI355 1-GPU entry is non-blocking; other entries of the same
# task still block on failure
optional:
  amd-mi355-1gpu: true
```

`ignore_changes` lists directories whose changes cannot affect a task. On
pull requests the scan drops the task when every changed file is Markdown or
lies under one of them. Pushes to `main` apply the same rule to
`kernel-benchmark` tasks only, since such a push leaves the compared kernels
unchanged, and keep every other task. Manual runs keep every task. The
per-commit kernel unit-test tasks list the runtime sources and runtime tests,
so a pull request that changes only the runtime skips them. That holds because
the kernel tests never import the runtime: the `kernel-tests-without-runtime`
pre-commit hook rejects such an import under `tokenspeed-kernel/test`.

```yaml
ignore_changes:
  - python/tokenspeed
  - test/runtime
```

`model_sources` lists the model modules (directly under
`python/tokenspeed/runtime/models/`) that a model-test task serves, including
those its model and draft model import. On pull requests the scan drops the
task when every changed file is Markdown, another model's module, or a test
under `test/runtime/` or `tokenspeed-kernel/test/`; a unit-test task keeps the
tests its definition names, as files or directories, and every test helper. A
module there belongs to one model when it defines `EntryClass` or a task lists
it; any other module, such as `utils.py`, is shared, and a change to it runs
every task. Speculative-decoding draft modules (file names with `nextn`,
`eagle`, `dflash` or `dspark`) are shared too, and `model_sources` may not list
them. The scan fails when a listed module does not exist, or imports a
module that belongs to one model without the task listing it too.

```yaml
model_sources:
  - python/tokenspeed/runtime/models/llama.py
  - python/tokenspeed/runtime/models/minimax_m3.py
```

`changed_paths: true` hands a pull request's changed paths to the task's
commands as `TOKENSPEED_CI_CHANGED_PATHS`, one path per line, so the suite can
pick its own tests. The scan sets it only where it narrows tasks: pull
requests with fewer than 300 changed files. The kernel unit-test tasks use it:
`tokenspeed-kernel/test/kernel_test_selection.py` runs the test files whose
op families a change names (`ops/<family>/`, an attention variant such as
`ops/attention/mla/`, `thirdparty/<package>/`, and the AMD
`ops/<arch>/<family>/`), the changed test files, and the tests that load every
kernel. A change to a core module, `conftest.py`, packaging, or anything else
that names no family runs every test. Dependencies between families are not
followed; pushes to `main` run every test.

The runtime unit-test tasks use it too: `test/runtime/run_ci_suite.py` keeps
only the test files the changes reach before it partitions the suite
(`test/ci_system/runtime_test_selection.py`). The suite narrows only when every
change is Markdown, a test file, or a model module: a module directly under
`python/tokenspeed/runtime/models/` that defines `EntryClass`. It then runs these
test files:

- The changed runtime test files.
- The tests that import a changed model module or a module built on it, or that
  name one of them, so `gpt_oss` matches a test serving `openai/gpt-oss-20b`.
- The tests that import any of these, directly or through other test files.

Any other change runs every test.

The scan makes the same plan before any runner starts
(`test/ci_system/runtime_suite.py`, which `run_ci_suite.py` uses too): for
each runner of a task, it narrows the suite as above, drops the files disabled
on that runner, and takes the partition. It drops the entries that would run no
test file, so a pull request that changes only kernel tests starts no runtime
suite, and one that reaches a single runtime test file starts only the
partition that holds it. The scan reads only tasks whose every command is a
plain `python3 test/runtime/run_ci_suite.py ...`; any other command, such as
`pytest test/cli` in `ut-runtime-1gpu-part-i`, keeps the task.

A reviewer can widen a pull request's tests. The `ci-full-tests` label turns
off every changed-path narrowing (vendor path filtering, `ignore_changes`,
and `changed_paths`), and each `CI-Extra-Changes: <path>` line in the description
counts as a changed path, such as a kernel family directory whose tests should
also run. The scan or plan job reads both from the pull request
(`test/ci_system/pr_test_scope.py`), so re-run the workflows after adding the
label or editing the description.

The NVIDIA PR workflow routes `b200-<Ngpu>` task labels to
`b200v2-<Ngpu>` by default. Set the `TOKENSPEED_B200_RUNNER_LABEL` repository
variable in GitHub Actions (`Settings` -> `Secrets and variables` -> `Actions`
-> `Variables`) to a non-empty runner family, such as `b200`, to override the
default without editing task YAML.
Slurm submissions clear this ARC-only mapping and use the declared task labels,
including when the NVIDIA workflow routes single-GPU tests to GB200.

To move only B200 1-GPU unit tests to GB200, set the Actions repository
variable `TOKENSPEED_CI_1GPU_UT_BACKEND` to `gb200`. Set it to `b200`, or
remove it, to restore B200. New workflow runs read this setting; changing it
does not move jobs already queued or running. The NVIDIA B200 Tests manual
workflow also accepts a `ut_1gpu_backend` override for that run.

Two-GPU unit tests have an independent `TOKENSPEED_CI_2GPU_UT_BACKEND` variable
with the same `b200` default and `gb200` option. The manual workflow accepts
`ut_2gpu_backend` for that run. Changing either setting leaves the other unchanged.

The GB200 route packs up to four single-GPU tests or two two-GPU tests into
one four-GPU Slurm allocation, keeping the two sizes in separate packs. Each
test runs concurrently in its own container and exclusive step, with separate
scratch space, logs, results, and a task timeout. CPU and memory shares follow
the GPU count: one quarter for a single-GPU task, one half for a two-GPU task.
Each container sees its assigned GPUs starting at logical `cuda:0`; concurrent
steps use disjoint physical GPUs. A final incomplete pack runs without waiting
for more work. A required failure fails the pack after the other tasks
finish. Missing results fail the task. The workflow retains changed-path
selection and waits for both unit-test routes before model tests.

The pack action uses `exec` so the Slurm dispatcher receives cancellation
signals sent to the step PID. During admission or polling, the dispatcher
requests cancellation of the pack's allocation. A separate step reports
availability only after a successful dispatch step. Only `unavailable`
allows the workflow to try another route.

Tests using four or more GPUs, model tests, and other vendors retain their existing routes.
Fork pull requests retain the B200 route. The GB200 route uses the existing
Slurm dispatcher, independently of exclusions for legacy GB200 GitHub runners.

Only `b200v2-*` jobs enable a persistent, node-local package cache. They reuse
pip downloads from `/raid/cache/pip` and explicitly downloaded release wheels
from `/raid/cache/wheelhouse`. When `FLASHINFER_CACHE_DIR` points elsewhere,
the jobs create the two directories beside that cache instead. This survives
runner pod recreation and avoids downloading the same large wheels again on
that node. Other runner families keep their existing cache behavior because
their cluster storage layouts may differ.

The engine installer reuses `tokenspeed-engine` wheels under
`CI_WHEEL_CACHE_DIR/tokenspeed-engine` on these runners and on Slurm's mounted
package cache. The key covers the engine and scheduler sources, Python ABI and
configuration, resolved Python build dependencies, Rust/C++ toolchains, native
system packages, and compiler settings. A source change invalidates the wheel
even without a version bump. Concurrent jobs build a missing wheel once under
a lock, then publish it atomically after an import check. Fork PRs and local
xgrammar source overrides bypass this cache. The installer logs cache hits and
build/install elapsed time. Each run prunes wheel directories, orphaned build
directories, and stale lock files untouched for 14 days; a hit refreshes the
wheel's timestamp.

In the MI350 workflow, when the plan includes both `ut-runtime-1gpu-part-i`
and MI350 model evaluations, that unit test uploads its engine wheel as a
one-day artifact. The evaluations look only in the same workflow run and
attempt. Each installer recomputes the key before using the wheel. A missing
artifact, failed transfer or key mismatch leaves the job to build from source.
Fork PRs and MI355 performance tasks skip this transfer.

The dedicated Rust workflow caches Cargo dependencies and workspace build
artifacts, with Python/native build inputs included in the key. GPU jobs share
only the final wheel: CMake build trees contain checkout-specific paths.

B200v2 CI stores FlashInfer tactics under `tokenspeed/flashinfer-autotune`
in the same persistent root as the package cache: an explicit `CI_CACHE_ROOT`,
the parent of `FLASHINFER_CACHE_DIR`, or `/raid/cache`. An explicit
`TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR` takes precedence.

On Linux B200 and B200v2 GitHub Actions runners, the second setup in
`run-arc` reuses the installed environment. After TERM, setup can end the
five-second grace period early if `pgrep` finds no matching processes. When
there are matches, `pidwait` waits for exit and `pgrep` checks again. All
checks share one deadline. If a required tool is unavailable or a check fails,
setup keeps the remaining grace period. Initial setup and final cleanup still
wait the full five seconds. All three passes retain the final KILL scan.

CI runner images are expected to provide `ninja`. Runner setup checks for the
executable and only refreshes apt metadata and installs `ninja-build` when it is
missing. This keeps source checkouts independently installable without making
every ephemeral GPU runner wait on package mirrors before installation.

For model evaluation and performance jobs, the `run-arc` and `run-npu` actions put
uv's cache in `.uv-cache` under the job's work directory, overriding an inherited
shared uv cache. The existing always-run work-directory cleanup removes this
general task cache on success or failure. EvalScope downloads use the dedicated
`HF_HOME/.uv-cache/evalscope` namespace when a runner provides `HF_HOME`, or an
explicit `EVALSCOPE_UV_CACHE_DIR` override. Only the `eval.install` and
`perf.install` stages use this cache, so every job still creates a clean virtual
environment. Runners without either location continue using the disposable job
cache. Unit-test, kernel benchmark, pip, and release-wheel caches retain their
existing policy.

Accuracy jobs also keep Triton's compiled kernels in `.triton-cache` under their
work directory. Lazy compilation during a request can then write its cache even
when the runner's shared `/cache/triton` volume is full. The directory survives
the task's server restarts, and the same job cleanup removes it. Compiler
options and test workloads are unchanged. Performance jobs retain the runner's
Triton cache policy so cold compilation is not newly introduced into measured
requests.

Model jobs load weights from the runner's shared Hugging Face cache
(`HF_HOME`) and must not pass `--download-dir` into the job's work directory.
The job cleanup deletes the work directory after every job, so a per-job
download fetches the full checkpoint again on every run. On the AMD runners
the work directory and the shared cache sit on the same node filesystem, so a
per-job copy does not add capacity either.

EvalScope perf jobs pass a local tokenizer directory to `--tokenizer-path`.
EvalScope loads a remote tokenizer ID through ModelScope into the job's
ephemeral home directory, which downloads it again for every job. The jobs
instead save the tokenizer from the shared Hugging Face cache into their
output directory before running the benchmark.

The same model jobs isolate MIOpen's writable user database and kernel cache
under `.miopen-db` and `.miopen-kernels` in their work directory. This avoids
SQLite I/O failures from a runner's shared cache. MIOpen's system database and
tuning settings remain unchanged. The job cleanup removes the writable caches.

The MI450 simulator launcher sets `TRITON_LIBHIP_PATH` to the ROCm SDK's
unversioned `libamdhip64.so` linker name. The gfx1250 PyTorch wheel and
TokenSpeed use separate Triton distributions in the same process, and both
accept this path while it still resolves to the same TheRock runtime.

To enable `push` and `workflow_dispatch` runs of the three PR test workflows
outside the official repository, set the `TOKENSPEED_CI_REPOSITORY` repository
variable at the same settings path to the configured repository's exact
`owner/repo` name. The official
`lightseekorg/tokenspeed` repository remains enabled without this variable.
Leave it unset or empty to keep push/manual GPU CI disabled in other
repositories. `pull_request` runs keep their existing behavior. The configured
repository must also provide the matching self-hosted runner labels and any
required secrets. This variable only controls the repository gate.

The NVIDIA PR workflow excludes `h100` and `b300` runners by default, including
for fork PRs where repository variables are unavailable. To temporarily remove
additional unavailable GPU runners from PR test matrices, set the
`TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS` repository variable to comma-separated,
case-insensitive substrings such as `gb200, mi355`. Matching uses the resolved
runner label after applying `TOKENSPEED_B200_RUNNER_LABEL`. `mi355` therefore
matches `amd-mi355-*`. The workflow ignores empty entries. Excluding every
runner in a workflow group skips its matrix job, while the workflow itself
still finishes. This variable applies to the three PR test workflows and manual
K8s Dispatch, which always excludes `h100,gb300` in addition to these entries.
Clear or unset it to restore all runner labels except the NVIDIA workflow's
`h100` and `b300` baselines.

The CI system derives `SM` from common runner label prefixes by default:
`h100`/`h200` use `sm90`, `b200`/`gb200` use `sm100`, and `b300`/`gb300` use
`sm103`. Use `runner.env.<label>` only for environment variables that should
override or extend the defaults for a single runner label.

PR workflows split runner labels by vendor and host architecture. `NVIDIA
B200 Tests` uses the `nvidia-x86` runner group, while the disabled `NVIDIA ARM
Tests` workflow uses the `nvidia-arm` runner group. The CI system
classifies GB300 as NVIDIA ARM, but no task YAML declares GB300, so it does
not enter default CI matrices.

### Vendor path filtering

Each vendor PR workflow starts with a job that classifies the changed files
with `test/ci_system/ci_path_filter.py` for its runner group and skips its GPU
matrix jobs when nothing requires that runner group. Each per-commit test
workflow, except the disabled `NVIDIA ARM Tests` and the scheduled
`NVIDIA GB300 Nightly Tests` (which have their own `scan` job), defines its
own jobs: a `plan` job that runs
`test/ci_system/plan.py --runner-group <group>`, one job per stage (such as
`unit-test` and `model-test`), and a `finish` job. A `model-test` job waits for
the workflow's unit tests. Each stage job runs one task per matrix entry with
an action from `.github/actions/`: `run-arc` on ARC runner pods, `run-npu` on
Ascend NPU runners, or `run-slurm` on the GB200 and GB300 Slurm clusters.
Among the CI test workflows, only `nvidia-b200-tests-pack.yml` is called by
another workflow instead of an event or a person: NVIDIA B200 Tests calls it
for each pack of unit tests. `Ascend NPU Tests` selects its operator tests with the NPU
manifest and its model tests with the NPU model paths in `plan.py` instead of the
rules below. The first matching rule decides (`ci_path_filter.py` holds the
full lists):

- Markdown files, tests of the CI scripts (`test/ci_system/test_*`), and the
  scheduler's own tests (`tokenspeed-scheduler/tests/` and
  `tokenspeed-scheduler/python/tests/`) require no runner group. No GPU task
  runs them.
- AMD sources under `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/`
  select MI350; `ops/gfx1250/` selects MI450. Tests under
  `tokenspeed-kernel/test/amd/gfx950/` or `amd/gfx1250/`, and
  benchmark suites under `tokenspeed-kernel/benchmarks/amd/gfx950/` or
  `gfx1250/` (including the corresponding `.json` files), each select their
  matching family: MI350 for gfx950 and MI450 for gfx1250.
  MI450 simulator scripts select only MI450.
- Vendor-owned paths (`tokenspeed-kernel-amd/`, `tokenspeed-mla/`, the
  `tokenspeed-kernel/test/<vendor>/` subtrees,
  `tokenspeed-kernel/benchmarks/nvidia/`, the tuned hipBLASLt tables, and
  vendor-specific requirements and CI scripts) require only that vendor's
  runner groups.
- The scan job classifies kernel sources by solution name: names such as
  `cuda`, `cute_dsl`, `flashinfer`, `deep_gemm`, and `trtllm` are NVIDIA;
  `gluon` is AMD. A vendor-named file whose content mentions another vendor
  stays shared.
- `test/ci` task YAMLs require only the runner groups matching their
  `runner.labels`. Their `workflow_stage` selects full coverage or import
  checks; adding or renaming an import-check task needs no filename registry.
  Missing or invalid task definitions retain conservative coverage, and
  invalid definitions in the checkout fail matrix validation.
- Other paths under `python/`, `test/`, `tokenspeed-kernel/`, and
  `tokenspeed-scheduler/` require every runner group.
- Each workflow's own YAML requires only its runner group; `workflow_dispatch`
  always runs. The manual `NVIDIA Kernel Benchmark` workflow requires none.

On a pull request, the `plan` job narrows a group's unit tests, model tests and
kernel benchmarks by the paths that require that group, so an AMD source next to
a GB200 task YAML does not widen the GB200 tests. Import checks and lists of 300
or more paths are not filtered.

Shared AMD adapters, helpers, dependencies, packaging, and unrecognized AMD
paths still select both families. Mixed changes take the union. Architecture
rules use both the current and previous filenames supplied by the workflows,
so moves between architectures retain coverage on both.

AMD adapters import implementations for both architectures. A change confined
to one architecture's Python sources therefore runs the other family's
`import-check` tasks in place of its full unit/model suites and benchmarks. Next
to shared changes, the `plan` job adds those tasks to the suites it narrows.
These reuse the existing API selection tests, which import the real adapters
and intercept kernel execution. Test-only and benchmark-only changes need no
cross-architecture import check. Full suites already exercise these imports.
The MI450 tasks use the existing CPU functional simulator; they do not measure
GPU performance. Manual runs keep full coverage, and potentially truncated
changed-path lists (300+ files) conservatively select full coverage.

MI450 simulator tasks share their ROCm and PyTorch pins through
`test/ci_system/mi450_sim_env.sh`. Each task sources it before running the
simulator and dependency installers in the same shell; standalone simulator
setup loads it as well. Update that file to change the stack: its pins override
inherited environment values. Changes to it select both MI450 tasks.
The simulator tasks use `install_kernel_deps_rocm.sh` to install kernel
dependencies without building the scheduler or Rust engine or installing the
serving runtime. Full ROCm serving installs reuse that script through
`install_deps_rocm.sh` before installing the runtime components.

PR and push diffs containing only `test/ci/**/*.yaml` run only the changed tasks,
with existing validation and runner/trigger rules. Diffs that also, or only,
touch kernel benchmark suites under `tokenspeed-kernel/benchmarks/` additionally
run every `kernel-benchmark` task, skipping unit and model tests. Other mixed,
empty, or potentially truncated diffs (300+ paths) keep the existing scope. Manual and nightly runs
retain their existing task selection.

`tokenspeed-kernel/test/` is laid out to feed the vendor rules. Tests whose
module-level gate (`is_cdna4()`, `is_cdna5()`, `is_amd()`, or an import from
`tokenspeed_kernel_amd`) skips them off AMD hardware live under
`tokenspeed-kernel/test/amd/`. Tests for one AMD architecture live under its
`gfx950/` or `gfx1250/` subdirectory; shared AMD tests stay outside those
directories. Keep fixtures and helpers with their tests so directory-based
coverage also applies to them. Benchmark infrastructure tests live under
`tokenspeed-kernel/test/benchmark/`; benchmark tests specific to a vendor or
architecture keep a `benchmark/` directory under that vendor or architecture.
Tests that require CUDA, CuTe DSL, FlashInfer,
DeepEP, DeepGEMM, TRT-LLM, FlashAttention 3/4, FlashMLA, Marlin, MNNVL, or
`tokenspeed-mla` live under `tokenspeed-kernel/test/nvidia/`. Everything else
(portable Triton kernels, registry and selection logic, tests that
parametrize over both vendors) stays at the top level. The vendor subtrees
mirror the top-level `ops/` and `thirdparty/` layout, and every subtree shares
the root `conftest.py`, `utils.py`, and `kimi3_reference.py`, so a test moves
between them without changing its imports. Put a new test in the narrowest
directory whose gate matches its module-level skip. A mixed test belongs at
the top level rather than in either vendor subtree.

## NVIDIA CI dependencies

Keep `bash test/ci_system/install_deps.sh` as the job entry point. A CPU
image build can source `test/ci_system/install_cuda_deps.sh` to reuse the
build tools, FlashInfer JIT cache sync and `cuda.txt` install. Keep
`flashinfer_jit_cache_installer.py` beside the helper for JIT cache targets.
The helper resolves that directory when sourced, so callers can change
directories before installing. The `cuda.txt` install respects the image's
pip configuration for externally managed Python environments.

Platform dispatch, nightly wheel staging, source builds and final verification
stay in the job. A preinstalled image never skips those checks.

An image can set `TOKENSPEED_CI_TORCH_CUDA` to its Torch CUDA runtime
(`major.minor`, e.g. `13.0`). The index must match the imported Torch runtime
even if nvcc is newer. Leave it unset on existing images to preserve the
current cu129/cu130 selection.

## Registration-level kernel benchmarks

The `kernel-benchmark-amd-gfx950` performance task compares exact kernel
registrations between two revisions. The `AMD Kernel Benchmark` workflow
discovers it as a dedicated `kernel-benchmark` stage and runs it without
waiting for `AMD Tests`, so the benchmark starts alongside unit tests. A
benchmark failure fails `AMD Kernel Benchmark`, not `AMD Tests`. Like the other
PR test workflows, its `finish` job reports the `finish` check that the default
branch requires. A failed benchmark, or a failed plan that keeps the benchmark
from running, therefore blocks merging.

Pull request runs compare the pull request's merge base with its head commit.
Main-branch pushes compare the previous and new commits. A manual
`AMD Kernel Benchmark` run uses its selected commit for both sides as a runner
smoke test. For a meaningful manual comparison, use `K8s Dispatch`: selecting a
pull request uses its target and head revisions, while selecting a commit
compares it with the latest `main`. Both revisions always execute serially in one task allocation.

The task requests the `amd-mi355-1gpu` runner pool and
exposes logical device 0. Each allocation must provide one `gfx950` GPU,
working ROCm device permissions, Git, Bash, Python virtual-environment support,
sufficient temporary storage, and access to the configured package indexes. The normal AMD
task executor provides runner cleanup and setup before invoking the benchmark.

The coordinator creates independent worktrees and Python environments inside
that allocation. Each revision installs its own ROCm kernel requirements and
uses isolated compilation caches. The automated task explicitly disables
profiling so regression measurements match production execution as closely as
possible. Direct manual worker runs on AMD retain Proton as their default.
A benchmark fails only when it exceeds both its merge-base relative and absolute
regression limits in each of three measurement rounds. Only cases that the
first round finds outside their budgets are re-measured, so a passing run costs
no extra time. Rounds that do not all exceed the budgets, and successful
added, changed, or missing cases, remain informational. Correctness, execution, environment, and
infrastructure failures fail the task.

The shared task executor uploads the task result and the benchmark's published
comparison in one Actions artifact. A separate `AMD Kernel Benchmark PR
Comment` workflow runs trusted code from the default branch as soon as
`AMD Kernel Benchmark` finishes, without waiting for unit or model tests. It
validates the untrusted artifact and exact source revision before
creating or replacing one bot-owned comment, including for fork runs whose
completion event omits the pull request association and for runs that finish
after the pull request merges. The comment workflow ignores closed, unmerged
pull requests. Runs where the benchmark task was not selected have no report,
and the comment workflow ignores them.

A merge base that does not contain the suite yields a candidate-only
bootstrap instead of a comparison. Changes to the comment workflow take effect
only after they merge, since `workflow_run` workflows execute from the default
branch. Manual runs produce summaries and artifacts but not pull request
comments.

`ROCR_VISIBLE_DEVICES=0` does not limit the shared cleanup process scan, so the
runner must provide scheduler-enforced GPU or process-namespace isolation. The
runner fleet must prevent two jobs from sharing one physical GPU.

The `kernel-benchmark-nvidia-sm100` task runs the same coordinator on
`tokenspeed-kernel/benchmarks/nvidia/sm100.json` with one sm100 GPU. It is
manual only: its regression limits have not been calibrated against NVIDIA
run-to-run noise, so no pull request or push starts it, it is not a required
check, and it publishes no pull request comment. Its results are the job
summary and the task artifact. Start it in one of two ways:

- `K8s Dispatch` with the task YAML and runner pool `b200v2` or `gb200`. The
  selected pull request or commit sets the compared revisions as described
  above.
- `NVIDIA Kernel Benchmark`, which runs on a B200 runner and measures its
  selected commit on both sides. Use it as a runner smoke test and to observe
  run-to-run noise.

The task prepares the runner with the shared CUDA install (`install_deps.sh`)
and sets `FLASHINFER_CUDA_ARCH_LIST=10.0a` so the coordinator's per-revision
`tokenspeed-kernel` editable builds inside each worktree target sm100 rather
than compiling unused architectures. A full sm100 comparison requires the
default `venv` mode, because `--environment-mode current` leaves both worktrees
without the compiled CUDA libraries. `Slurm Dispatch` also accepts this task on
GB200 (not GB300, because the suite targets sm100). Its source archive carries
the base and candidate revisions in a local Git bundle, so the coordinator
creates both worktrees without network access, and the report copies the
`published/` directory and includes `published/summary.md` in the job summary.
Changes under `tokenspeed-kernel/benchmarks/nvidia/` start no AMD benchmark.

Harness, suite, correctness, timing, and local reproduction details are in the
[kernel benchmark documentation](../../tokenspeed-kernel/benchmarks/README.md).

## Slurm with Pyxis/Enroot

`NVIDIA Kernel Library Tests` runs parts i and ii in parallel by default,
each with its own four-GPU allocation. Part i runs the DeepGEMM and MLA checks;
part ii runs the remaining kernel and distributed runtime tests. Both parts
use the same resolved commit and share the existing installation recipe, but
each allocation performs its own setup. Scheduled and manual runs remain
serialized. Same-repository PRs whose titles contain `sm107` (case-insensitive)
also run both parts, including draft PRs. Opening, updating, reopening, editing,
or marking a PR ready for review rechecks the title. PR runs test the event's
merge commit, with independent concurrency per PR; newer runs supersede that
PR's previous run, and closing the PR cancels it. Fork PRs remain manual-only
after review, matching the other Slurm workflows.
Turn off `split_tests` in the Actions UI to run the original combined suite in
one allocation, or pass `-f split_tests=false` to `gh workflow run`. Pass
`-f container_image=<image>@sha256:<digest>` to qualify an immutable
`ghcr.io/lightseekorg/tokenspeed-runner` image override instead of the pinned
default. Scheduled runs and matching PRs use the pinned image and split mode.
Each part uploads its own report artifact.
Direct dispatch of `ut-tokenspeed-kernel-nvidia-arm.yaml` keeps the combined
suite unless `TOKENSPEED_KERNEL_TEST_PART` is explicitly set to `i` or `ii`.

`slurm_submit.py` submits an existing task YAML without copying its server,
evaluation, performance, or threshold configuration into a second format. It
targets one task at a time. By default the task uses one node, and the GPU count
comes from the selected runner label, such as `gb200-4gpu`.

An eval or perf task can request multiple nodes with an explicit topology:

```yaml
triggers: [slurm]
runner:
  labels: [slurm-gb200-4node-4gpu]
slurm:
  nodes: 4
  gpus_per_node: 4
```

Multi-node tasks must use exactly one of the `nightly`, `per-commit`, or `slurm`
triggers and a `slurm-*` runner label, so only their dedicated workflow or the
manual Slurm dispatcher can select them. The GPU count in the label must equal
`slurm.gpus_per_node`.

For a multi-node task, the generated batch script extracts the committed source
snapshot into a server workspace on every node and a separate client workspace
on the first node. It starts one containerized server task per node, then runs
the readiness probe plus eval/perf stages in the first node's client workspace.
Keeping the workspaces separate prevents concurrent install stages from writing
the same source tree. The server command is identical on every node. TokenSpeed derives
`nnodes`, `node_rank`, and the rendezvous address from the Slurm step
variables. Do not add those flags to the task's server command. The script
tees the server step's output into `server.log` in the job's artifact
directory, where the client step reads its startup spans. When the
client step exits, the script terminates the server step and removes each
node's local snapshot.

The submitter expects Pyxis/Enroot support in Slurm. Before submission it
archives the clean, committed `HEAD` into the artifact root. The compute node
extracts that immutable snapshot under `SLURM_TMPDIR` and mounts it at
`/workspace`, so the checkout itself does not need to be shared. The artifact
root, cache directory, and any additional host mounts do need to be visible at
the same paths on the login and compute nodes. The launcher defaults to the
digest-pinned `ghcr.io/lightseekorg/tokenspeed-runner` image from
`test/ci/run_slurm.sh`. When testing a different build, override it with
`--container-image` (or `TS_CI_CONTAINER_IMAGE`). The container needs Python
and pip. If PyYAML is absent, the job installs `PyYAML>=6,<7` into its
job-local `/tmp` before starting the pipeline. Images that already provide
PyYAML do not perform this bootstrap.
Task commands that prepend source directories to `PYTHONPATH` must preserve its
inherited value so these bootstrapped dependencies remain importable.

The generated `sbatch` command uses `/tmp` as its working directory because the
login-node checkout may not be mounted on compute nodes.

By default, the task's top-level `install` stage runs so a runner/base image
tests the exact committed checkout. Task-specific `eval.install` and
`perf.install` stages run afterward.

The install stage picks up `tokenspeed-mla` from the snapshot only when the
dispatching workflow sets `INSTALL_TOKENSPEED_MLA_FROM_SOURCE=1`, which the
per-commit workflow derives from the diff and the manual dispatcher sets for any
requested pull request. The generated `srun` steps name that variable in
`--container-env` so it reaches the install stage. Without it the job tests the
`tokenspeed-mla` wheel pinned in
`tokenspeed-kernel/python/requirements/cuda-thirdparty.txt`. That pin and the
in-tree package carry the same version, so pip keeps the wheel and an unreleased
in-tree kernel change never runs.
Tests of unreleased MLA implementation behavior, such as KV packing compilation
reuse, import the in-tree package in a subprocess with an explicit `PYTHONPATH`.
This keeps those checks independent of the installed wheel used by API tests.

The job gets the node exclusively by default so another job cannot contend for
its GPU or fixed service ports. Runtime cleanup is
scoped to the Slurm job and never kills unrelated listeners on the node.

Render the exact `sbatch` command and job script without submitting:

```bash
python3 test/ci_system/slurm_submit.py \
  --config test/ci/eval/qwen3.5-397b-a17b-nvfp4-dp4ep4-evalscope-aime25.yaml \
  --partition batch \
  --render
```

Rendering a multi-node config also validates the two-step orchestration without
allocating nodes. The output should contain a four-node `sbatch`, a server
`srun` with one task per node, and a one-node client `srun` with `--relative=0`.

Submit the same evaluation and follow its output:

```bash
python3 test/ci_system/slurm_submit.py \
  --config test/ci/eval/qwen3.5-397b-a17b-nvfp4-dp4ep4-evalscope-aime25.yaml \
  --partition batch \
  --cache-dir /mnt/lustre01/$USER/tokenspeed-cache \
  --follow
```

Submit every eval/perf YAML that declares an exact runner label:

```bash
python3 test/ci_system/slurm_submit.py \
  --all \
  --runner gb200-4gpu \
  --partition batch \
  --cache-dir /mnt/lustre01/$USER/tokenspeed-cache
```

`--trigger manual` (or another trigger) optionally narrows `--all`. Bulk
selection includes `kernel-benchmark` tasks whose target architecture matches
the effective runner (excluding, for example, SM100 benchmarks mapped onto
GB300); their source archive includes a Git bundle with the comparison
revisions. The script submits all matching tasks before `--follow` starts, so
their Slurm jobs can run concurrently.

On a Slurm coordinator, use the shell launcher for manual scheduling. It
supplies the cluster's shared artifact/cache paths and pinned runner image.
The defaults target GB200. On GB300, set the shared paths under
`/data/home/$USER`:

```bash
TS_CI_ARTIFACT_ROOT=/data/home/$USER/tokenspeed-slurm \
TS_CI_CACHE_DIR=/data/home/$USER/tokenspeed-cache \
TS_CI_LOCAL_MODEL_ROOT=/scratch/$USER-models \
test/ci/run_slurm.sh \
  test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml \
  --runner slurm-gb300-4gpu \
  --type eval \
  --wait
```

GB300 server containers mount `TS_CI_LOCAL_MODEL_ROOT` read-only at `/models`.
It defaults to `/scratch/$USER-models`, the node-local RAID path. The Kimi-K3
GB300 tasks use pinned snapshots below that mount so weight loading does not
read the shared Hugging Face cache. Synchronize these directories to every
eligible GB300 node before enabling the tasks:

```text
moonshotai--Kimi-K3/9f62e4e9fffbd0a83ddd60e1c209d828994b3569
nvidia--Kimi-K3-NVFP4/f8c5234a0a880bcc6cbf779a315e7ee2f405b812
Inferact--Kimi-K3-DSpark/cf6b8244620e7ea4b0651d214f28e89eac75bed6
```

### Packed UT overflow

The NVIDIA B200 workflow prefers GB200 for its configured 1-GPU and 2-GPU
packs. Before dispatch, it checks idle dispatcher counts using the repository's
`TOKENSPEED_CI_RUNNER_READ_TOKEN` secret (organization **Self-hosted runners:
read** permission). The number of GB300 candidates is bounded by the idle
dispatcher count, independently of the two-node compute limit. Every pack is
eligible for B200 fallback when it is enabled.
Candidates with a free GB200 dispatcher first check Slurm idle capacity there
before submitting. If either layer is full, the pack may borrow an idle GB300
node. If no GB300 dispatcher is available or admission is refused, its tasks
may use B200 runners. Packs without a B200 route return to the normal
GB200 queue when GB300 admission is refused. Set
`TOKENSPEED_CI_UT_PACK_GB300_FALLBACK=false` to disable GB300 borrowing. B200
borrowing is off until `TOKENSPEED_CI_UT_PACK_B200_FALLBACK=true`; set it to
`false` to disable new B200 borrowing. Missing runner-list permission skips
opportunistic Slurm probes; B200 fallback still works when enabled, otherwise
packs retain the normal GB200 route.

Both pack sizes share a **two-node GB300 limit across workflow runs**. Every
GB300 dispatcher must use the same `TS_CI_ARTIFACT_ROOT` on a filesystem that
supports shared `flock` locks. Admission holds that lock while checking and
submitting; all nonterminal jobs marked `tokenspeed-ut-pack-gb300` count,
including pending/completing jobs and jobs whose dispatcher exited. Other GB300
workloads keep their existing scheduling. Each pack still uses one exclusive
four-GPU node, with four 1-GPU slots or two 2-GPU slots.

Capacity snapshots cannot reserve a GitHub runner or a Slurm node. Admission
checks Slurm again on the selected dispatcher. GB200 idle packs and GB300
borrowing use idle nodes and actual scheduling: Slurm's test-only start
estimate can miss backfill opportunities. If a job still cannot start after
60 seconds, it is withdrawn only while pending, and only a confirmed
never-started job continues through the fallback routes. A started or failed
test is never rerun on another cluster. Reports retain the exact source SHA
and effective GPU runner.

B200 overflow expands each Slurm pack into independent tasks through the
`run-arc` action, using the ordinary B200 1-GPU and 2-GPU runner labels.
Tasks keep their original selection, device count, source checkout and
artifacts. ARC and Kubernetes schedule each task's GPU request. There is no
pack-level concurrency queue or separate 16-GPU borrowing limit; the runner
pools and available cluster resources determine capacity.

ARC and Kubernetes allocate available B200 GPUs through the existing runner
pools. If capacity fills before a fallback starts, it waits in the normal B200
queue; pending B200 tasks do not migrate to Slurm when nodes become idle.
A started or failed B200 task is not retried on another cluster. Enabling
this option requires the ordinary 1-GPU and 2-GPU runner labels to be provisioned
on the B200 hosts intended for borrowing; no additional dispatcher is needed.

### B300 DeepSWE

`B300 DeepSWE` is a manual, single-node 8-GPU workflow for Kimi K3. It starts
the local Kimi K3 snapshot under
`/raid/cache/huggingface/hub/models--moonshotai--Kimi-K3`, then runs Kimi Code
0.29.0 inside the pinned DeepSWE v1.1 Docker tasks through Pier 0.3.1. The
default smoke run selects the same deterministic 10-task subset (`seed=0`).
The workflow also exposes one-task bring-up and the full 113-task corpus.

The repository-scoped `b300deepswe-8gpu` runner is isolated from the normal
B300 pools and mounts the host Docker socket. GitHub Actions loads the workflow
definition only from `main`, and the workflow rejects fork pull requests. An
optional pull request input may select code only from a branch in this
repository. Keep the workflow manual unless the runner moves behind an approval
environment.
The preflight fails if an out-of-cluster Docker workload is already using the
GPUs, because Kubernetes cannot account for those allocations.

Pier's restricted egress proxy permits the agent to reach only the runner Pod
IP on HTTP port 80. Kimi Code receives the local TokenSpeed endpoint through
`KIMI_MODEL_*`. Task containers retain DeepSWE's `no-network` policy. The
workflow fails on incomplete/error trials and optionally on a binary-reward
minimum. The default minimum is zero because a 10-task sample is not a stable
regression threshold.

The `Slurm Dispatch` workflow exposes a `cluster` input. `gb200` keeps the
existing `slurm-dispatch` coordinator and runner defaults. Selecting `gb300`
with every other input left at its default keeps the same logical B200/GB200
tasks and filters, but maps their runner labels to the matching `gb300-Ngpu`
hardware. A selected YAML follows the same rule. YAMLs that already declare a
`gb300-Ngpu` or `slurm-gb300-Ngpu` label pass it through unchanged. Five
`slurm-dispatch-gb300` coordinators form one shared pool for manual, nightly,
and per-commit submissions.

The `NVIDIA GB200 Tests` workflow runs single-node `slurm-gb200-*`
tasks through the `slurm-dispatch` coordinator. Qwen four-GPU tasks migrated
from B200 use `slurm-gb200-4gpu`: the 397B NVFP4 AIME25 evaluation and the
35B FP8 DeepEP GSM8K evaluation.
The migration preserves their existing commands, triggers, and score
thresholds.

It runs automatically for relevant pushes to `main` and non-draft,
same-repository pull requests. Manual dispatch selects the `manual` trigger.
The ordinary NVIDIA ARM workflow excludes `slurm-*` tasks. The GB200 and
GB300 workflows do not apply `TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS`, so the
Kubernetes `gb200` exclusion does not disable these tasks. Their model tests
wait for their unit tests. Closing a PR cancels its run.
The approved-PR and latest-main retry workflows also cover this workflow.

`Slurm Dispatch` includes `slurm-gb200-4gpu` in its default bulk runners.
Its default `eval,perf` selection covers the two migrated evaluations.

The `NVIDIA GB300 Tests` workflow selects single-node unit tests and
multi-node model tasks and submits them through the `slurm-dispatch-gb300`
coordinator pool used by manual dispatch. The BF16 TP projection task runs
on four GB300 GPUs on one node. The workflow runs for pushes to `main` and
for non-draft pull requests whose head branch belongs to this repository.
Pull-request runs execute the merge commit's dispatcher, so
the run covers dispatcher changes before merge. The workflow skips fork pull
requests until the coordinator pool uses ephemeral runners with a protected
approval environment. Use the manual `Slurm Dispatch` workflow after review.
New commits cancel the older run for the same pull request. On `main`, the
workflow runs inside `Main Tests`.

Submission is fail-closed and requires the repository variable
`TOKENSPEED_CI_GB300_SLURM_PER_COMMIT_ENABLED` to equal `true`. The dedicated
switch is separate from `TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS`: this workflow
does not pass that variable to its task plan, so entries such as `gb300`
cannot filter the matrix here. During this workflow's
bootstrap only, leave the switch unset. After dispatcher support reaches
`main`, set it to `true` and re-run the merge commit's workflow.

`Retry Failed Latest Main CI` also covers `NVIDIA GB300 Tests` through
`Main Tests`. Its hourly or manual scan retries failed jobs from completed,
failed `Main Tests` runs on the latest `main` commit, using the original run and commit. The retry workflow
stops after three total attempts (the original plus two retries). The scan
skips older commits.

The `NVIDIA GB300 Nightly Tests` workflow runs every day at 18:17 UTC and
also supports manual dispatch from `main`. It selects only multi-node model
tests with the `nightly` trigger, then restricts the generated matrix to
`slurm-gb300-*` runners before submitting through the GB300 coordinator pool.
The runner filter keeps future GB200 nightly tasks out of the GB300 workflow.
Submission is fail-closed until `TOKENSPEED_CI_GB300_SLURM_NIGHTLY_ENABLED` is
set to `true`. This switch is independent of the per-commit workflow's enable
variable.

The two-node Kimi K3 tasks declare `slurm-gb300-4gpu`, `slurm.nodes: 2`, and
`slurm.gpus_per_node: 4`. The runner label describes GPUs per node, while the
Slurm topology fields describe the allocation. The NVFP4 DSpark task pairs the
pinned `nvidia/Kimi-K3-NVFP4` target with `Inferact/Kimi-K3-DSpark` and
preserves the draft checkpoint's required `attn_res` auxiliary stream.
The MXFP4 DSpark OCRBench and MMMU-Pro Vision tasks are nightly baselines that
use a pinned Kimi Vendor Verifier revision. You can still rerun either
YAML explicitly through `Slurm Dispatch` with the `gb300` cluster.

GB200 examples:

```bash
# One existing YAML:
test/ci/run_slurm.sh \
  test/ci/eval/qwen3.5-397b-a17b-nvfp4-evalscope-aime25.yaml \
  --follow

# Every existing YAML for one exact runner label:
test/ci/run_slurm.sh --all --runner gb200-4gpu --trigger manual

# Migrated Qwen four-GPU evaluations:
test/ci/run_slurm.sh --all --runner slurm-gb200-4gpu \
  --type eval --trigger manual

# List Kimi eval/perf tasks from PR 795 for two runner labels:
test/ci/run_slurm.sh \
  --pr 795 \
  --all \
  --runner b200-4gpu \
  --runner gb200-4gpu \
  --match kimi \
  --list

# Submit selected task types; repeat --type and --match as needed:
test/ci/run_slurm.sh \
  --pr https://github.com/lightseekorg/tokenspeed/pull/795 \
  --all \
  --runner b200-1gpu \
  --runner b200-2gpu \
  --type ut \
  --type eval \
  --type perf \
  --match kimi \
  --follow
```

This is a manual launcher, not a GitHub Actions runner. Override its defaults
with `TS_CI_ARTIFACT_ROOT`, `TS_CI_CACHE_DIR`, or
`TS_CI_CONTAINER_IMAGE`.

Slurm containers keep compiled kernels in the shared cache, because folders
inside the container, such as `/tmp`, are discarded with it.

- DeepGEMM (`DG_JIT_CACHE_DIR`) and CuTe DSL (`CUTE_DSL_CACHE_DIR`) use one
  directory for all nodes, `deep_gemm` and `cute_dsl`. Both write an entry to a
  temporary directory and publish it with an atomic rename, so nodes can compile
  the same kernel at once.
- Triton (`TRITON_CACHE_DIR`) and FlashInfer (`FLASHINFER_WORKSPACE_BASE`, to
  which it appends `.cache/flashinfer`; `XDG_CACHE_HOME` alone does not redirect
  it) use one directory per node, `nodes/<node name>`. Nodes must not share
  these: when two nodes compile the same kernel at once, one rewrites the files
  the other is reading, which on NFS fails with `Stale file handle` or a bus
  error.

The default Slurm image pins Torch 2.14.0 and FlashInfer 0.7.8 by image digest.
CUDA job setup installs FlashInfer 0.7.8 and cuDNN Frontend 1.34.0 from
the checkout's CUDA requirements. Keep the FlashInfer Python pin, release
cubin checksum, and JIT-cache version aligned. Blackwell job setup resolves
the JIT-cache providers from the matching FlashInfer CUDA index and verifies
their installed versions after dependency installation.

`--pr` accepts a pull request number or GitHub URL. It fetches the PR head and
merges it into the launcher's committed `HEAD` in an isolated temporary
worktree. The launcher does not modify the original checkout, and submitted
jobs use an immutable archive of that merged commit. A merge conflict stops
the launcher before it submits any job.

Concurrent submissions publish each commit's snapshot without replacing an
existing archive. Reuse requires byte-for-byte agreement with a fresh Git
archive. A mismatched snapshot fails submission, and the submitter leaves the
existing archive unchanged.

`--source-pr` accepts the same values but only labels the report. It neither
fetches nor merges, and is for callers that already checked out the pull
request's merge commit.

Repeat `--runner` to select multiple exact labels. Repeat `--type` to select
from `ut`, `eval`, and `perf`. Without `--type`, the
backward-compatible default is `eval` plus `perf`. Repeat `--match` to select
tasks whose name, YAML path, server command, or selected task command contains
any supplied substring (case-insensitive). `--list` prints the final matrix
without creating snapshots or submitting jobs, while `--render` prints the
generated Slurm commands and scripts.

`--wait` keeps the dispatcher process alive until every submitted Slurm job
reaches a terminal state. `--report-dir PATH` then collects a `manifest.json`,
Markdown summary, per-job logs, and available `result.json` files under
`PATH`. The command succeeds only when every job reaches `COMPLETED` and every
required packed task has a passing result. Completed and failed allocations
allow up to 60 seconds for packed task result files, optional ones included, to
become readable, so a failed task does not make its siblings look failed.
SIGINT or SIGTERM while waiting calls `scancel` for the jobs submitted by that
command.

Packed tasks show their own results rather than the allocation's combined exit
status. A task is complete once both its result and exit code are recorded;
later slots can remain running while an earlier slot finishes. Failed tasks
include a bounded error excerpt in the summary and an Actions annotation
(a warning for optional tasks). Excerpts prefer failed test names and explicit
errors, including evaluation scores that do not meet their thresholds, over
ordinary log output. If an allocation ends before a task records its
result, the report identifies the allocation state and missing result, after
any explicit error found in the task's log. Each task's container step is named
`tokenspeed-slot-<slot>`, so the report also adds that step's state and exit
code from Slurm accounting, or notes that Slurm recorded no step for the task.
The packed-job summary links to the full artifact and lists each task's log
filename.

Each `result.json` also records the task's wall time and its serving startup
time. `pipeline.py` serves every task with `TOKENSPEED_STARTUP_TIMING=1`, so
each server, including one a test starts itself, logs its startup phases (see
[Measure startup timing](../../docs/guides/startup-timing.md)).

| Field | Meaning |
| --- | --- |
| `started_at`, `duration_s` | Task start (UTC) and wall time, from runner setup to the result. |
| `command_results[].started_at`, `command_results[].duration_s` | Start (UTC) and wall time of each command. |
| `serving_startup.waits` | One entry per managed-server launch, or per readiness wait for an external server, across all attempts: `attempt`, `started_at`, `duration_s` to readiness or failure, and `ready`. |
| `serving_startup.phases` | Per startup phase: `spans`, `errors`, `max_duration_s` (slowest process, summing repeated spans per process), `total_duration_s` (all ranks and servers), `jit_compiles` (summed) and `max_jit_compile_s` (slowest process, summed per process). |
| `serving_startup.spans` | Every finished span, with `source` naming `server.log` (the managed server's log, or the multi-node server step's output), a per-role log under `.ci-artifacts/` announced by a disaggregated serve script, or the `command_results` entry whose output held it. |

`serving_startup.phases` and `.spans` cover the last attempt, like
`command_results`.

Each `manifest.json` row also carries the job's Slurm `submitted` and `started`
timestamps and `queue_s`, the seconds between them (null for a job that never
started). Packed tasks share their allocation's queue time.

The manual `Slurm Dispatch` GitHub workflow runs on the organization runner
with the `slurm-dispatch` label. That runner belongs on the Slurm coordinator
and only needs GitHub runner prerequisites, this repository, Python/PyYAML, and
Slurm client commands. It does not need GPUs. Leaving the PR input blank
checks out the exact commit selected by the workflow's branch/ref. Selecting
`main` tests its commit at dispatch time. Otherwise the workflow merges the
requested PR into a trusted `main` checkout. From the Actions UI, optionally
provide a PR, comma-separated runner labels and task types, and an optional
comma-separated task/model filter. The workflow submits the selected matrix,
waits for all jobs, writes the aggregate table to the GitHub step summary, and
uploads the collected report directory as an artifact. It excludes long-running
MMLU tasks by default. When that coverage is required, explicitly enable
`include_mmlu` in the manual workflow inputs.

The optional `container_image` input overrides the trusted dispatcher's default
for validating a new runner image before it becomes the default. It accepts
only digest-pinned `ghcr.io/lightseekorg/tokenspeed-runner` images and rejects
mutable tags and images from other registries or organizations.

The `yaml` input is `off` by default. Select one listed CI YAML to run that YAML
independently of the bulk runner, type, match, trigger, and MMLU filters. On
GB200, the dispatcher submits every B200 or GB200 runner label declared by the
selected YAML as its own Slurm job. On GB300, the dispatcher submits those
logical labels on the corresponding GB300 runner and submits native GB300
labels unchanged.

To test a same-repository branch without opening a PR, leave `pr` blank:

```bash
gh workflow run slurm-dispatch.yml --ref <branch> -f cluster=gb200
```

The Slurm wrapper defaults to the digest-pinned Torch 2.14 / CUDA 13.0 runner
image. The install stage checks the final Torch, TRTLLM, and CuteDSL KDA versions
against the checkout's requirements and checks Torch's CUDA runtime, so a later
dependency install cannot silently downgrade the tested stack.

For PR input, the manual workflow keeps the dispatcher checkout on trusted
`main` and merges the requested PR only in the submitter's temporary worktree.
Without PR input, the selected branch also supplies dispatcher code: select
only trusted same-repository refs for the persistent coordinator. The per-commit
workflow instead executes a same-repository PR's merge commit so dispatcher
changes can be validated before merge. Fork PRs must not use that path while
the coordinator pool is persistent.

For a YAML with multiple runner labels, select one or more explicitly with
repeated `--runner`.
Adjust site-specific scheduling with `--time` and `--nodelist`. The launcher
passes exported `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` values automatically
without writing their values into the job script.

The launcher writes submitted job snapshots, scripts, metadata, logs, and run
results below the `--artifact-root` directory (`test/ci/run_slurm.sh` defaults
it to `/mnt/nfs01/$USER/tokenspeed-slurm`, overridable with
`TS_CI_ARTIFACT_ROOT`). `--render` only prints the command and script; it does
not create or submit them. The artifact root must be writable from the compute
node and should be on shared storage. `--cache-dir` mounts a persistent host
cache at `/home/runner/.cache`, matching the NVIDIA release image, and points
the Hugging Face and XDG caches there. The directory must likewise be visible
on the compute node.

### Retry unsuccessful Slurm cases

Open **Actions → Retry Failed CI Cases → Run workflow** and enter the run URL
or ID (for example, `34550905154`) in `source_run`. The latest completed attempt
of **Slurm Dispatch**, or a previous retry, supplies the failed cases.
The workflow skips only `COMPLETED` cases with exit code zero and `ok: true`.
Retries reuse the original submission scripts and source snapshot, preserving
the tested commit, image, configuration, and GPU allocation. The original
report artifact and coordinator's `scripts/` and `snapshots/` must still exist.
The existing Slurm Dispatch scheduler defaults and PR installation mode apply.
On retry, the workflow updates the known PyYAML bootstrap command to use the
mounted pip cache, a 120-second socket timeout, and at most three installation
attempts 10 seconds apart. Exhausted attempts stop before evaluation. This
only changes dependency download handling. Retained files, source commit,
image, and test configuration stay unchanged.
For workflows with one case per GitHub job, use **Re-run failed jobs**.
