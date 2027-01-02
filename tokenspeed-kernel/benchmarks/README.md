# Kernel benchmarks

This directory contains suites for measuring TokenSpeed operations and their
selected kernel registrations. The benchmark harness separates operation-specific
input and correctness logic from shared device timing and result reporting.

Suites are organized as `<vendor>/<arch>.json`, one per target platform.
Benchmark cases are grouped by model and operation family in files referenced by
the hardware suite. They use representative model inputs and exercise normal
operation dispatch, covering both kernel selection and execution.

Each operation family and mode owns one generator under
`tokenspeed_kernel/benchmark/generators/`. The harness loads built-in
generators, and `set_benchmark_generator` registers additional ones.
Every generator reuses the same harness, timer, and validators.

## Benchmark requests

Each request identifies an operation family and mode, supplies parameters for
that operation's generator, and may select a solution or exact registration.
The generator interprets parameters such as shapes and data types and returns
the callable, arguments, and correctness work needed by the harness. For
example, a dense BF16 batched GEMM request against one exact registration:

```python
from tokenspeed_kernel.benchmark import (
    BenchmarkRequest,
    GraphBenchmarkConfig,
    GraphTimer,
    KernelBenchmarkHarness,
)
from tokenspeed_kernel.platform import current_platform

harness = KernelBenchmarkHarness(
    GraphTimer(
        GraphBenchmarkConfig(
            eager_warmup_iterations=5,
            replay_warmup_iterations=3,
        )
    ),
    platform_provider=current_platform,
)
result = harness.run(
    BenchmarkRequest(
        family="gemm",
        mode="bmm",
        parameters={
            "batch": 12,
            "M": 1,
            "N": 512,
            "K": 128,
            "dtype": "bfloat16",
            "validation": {
                "runs": 5,
                "atol": 0.015,
                "rtol": 0.015,
            },
        },
        solution=None,
        registration="gluon_bmm_a16w16_gfx950",
        cold_cache=True,
        seed=42,
    ),
    measurement_blocks=30,
)
```

Exact-registration benchmarks invoke the named registration through its normal
public behavior. Any internal fallback remains owned by the operation, and the
benchmark harness does not change it.

## Timing

The shared timer measures warmed graph replay of the selected registration.
Input creation, selection, compilation, eager warmup, graph capture, replay
warmup, correctness checks, and result serialization are outside the reported
device time.

By default, each captured invocation clears the device caches immediately
before the operation runs. Device events surround only the operation, so the
reported time excludes cache clearing. A case can set `cold_cache` to
`false` for hot-cache experiments.

A timer runs every case on one stream, as serving captures its graphs on one
stream, so kernel state cached per stream stays shared across cases as it is
across a server's graphs.

Each measurement block reports the device time for one captured operation
invocation. Cases inherit the suite's `measurement_blocks` value unless they set
an explicit override. Eager and graph-replay warmup counts remain suite-wide.
Warmup settings and cache mode must match across revisions before measurements
can be compared. Measurement-block counts may differ.

The result contains the raw device-time samples, resolved registration, timing
mode, and structured failure information. Suite-level comparison uses the
sample median.

## Correctness

The operation generator owns correctness checking, which is opt-in. The
generator selects a registered reference solution, constructs candidate and
reference calls over the same fresh inputs, and declares a validator for
each output that needs checking. Outputs that do not require validation use
no validator.

The generator declares how many fresh input sets to run, and each validator
receives every run's candidate/reference pair for its output along with
validator-specific options. The built-in `close` validator accepts absolute
and relative tolerances; `set_output_validator` registers additional
validators. Generators typically compare against the operation's
registered `torch` solution, the PyTorch references under
`tokenspeed_kernel/numerics/torch/`.

Correctness runs before timing. A failure prevents the case from producing a
successful measurement. Correctness remains within the revision-local process,
and tensor values are never serialized for cross-revision comparison.

## Suite contract

A suite declares:

- the required hardware vendor and architecture;
- shared eager and graph-replay warmup counts, plus a default measurement-block
  count;
- stable case IDs, comparison epochs, and definitions;
- per-case relative and absolute regression limits; and
- `min_regression_absolute_us`, the smallest absolute limit any case may use.

The minimum absolute limit reflects timing resolution rather than performance
intent: separate processes can measure the same small kernel a fraction of a
microsecond apart, so a tighter limit would flag process-to-process noise.

A case may set `measurement_blocks` when its noise profile requires more samples
than the suite default. The suite runner records the effective value with that
case's result; the suite's single benchmark harness receives that value for
each case.

The optional `case_files` list composes model-and-operation case files into the
hardware suite. Case IDs remain unique across the composed suite.
Case files may define `common_parameters`; the loader merges them into every
case, with parameters written on an individual case taking precedence.

A top-level parameter may be a non-empty list. The loader expands all such lists
as a Cartesian product and appends an index (`_0`, `_1`, and higher) to the case
ID. Parameter names are sorted alphabetically to determine dimension order;
list order determines each dimension's value order. A one-element product
retains the original case ID.
Use separate case entries when shape classes need
different policies or do not form a Cartesian product. This expansion applies only
to direct parameter values; lists inside nested parameter objects remain literal.
Wrap a literal top-level list in an outer expansion list, such as `[[1, 2, 3]]`.
Changing list contents or order can remap numbered IDs, so treat the grid as part of
the case identity.

`comparison_epoch` is an opaque equality token used only to decide whether
baseline and candidate measurements are comparable. It has no ordering and
creates no backward-compatibility requirement. When an operation's
performance-relevant semantics change while retaining the same operation and
case identity, advance it. For example, adding a consumer fusion without
renaming the operation starts a new comparison epoch. For ordinary kernel
implementation changes or benchmark harness and CI changes, do not advance it.
Those kernel implementation changes are what the benchmark is intended to
compare, while the comparison tooling represents and checks
timing-infrastructure compatibility separately.

Compatible cases must have the same ID, comparison epoch, definition, warmup
settings, cache mode, and recorded hardware. Their measurement-block counts may
differ. The comparison reports the resolved registration, which may change
because dispatch is part of the behavior under test. Added and changed cases
appear in the report without comparison. A baseline case missing from the
candidate also appears in the report.

Regression policy comes from the merge-base suite, so a candidate cannot weaken
its own gate by changing a threshold. A benchmark is a regression only when its
median slowdown exceeds both the configured relative and absolute limits.

The variation between benchmark processes is several times larger than the
sample spread within one process, and it occasionally shifts a single
process by more than a budget. A single base/candidate pair therefore cannot
settle a verdict. The comparison runs every case once per revision, then
re-measures only the cases outside their budgets in further rounds. Each
round starts fresh baseline and candidate processes, and the revision that runs
first alternates between rounds. The round with the median relative change
supplies the reported times and the verdict. If one round finds a regression
and another an improvement, the measurement cannot tell the direction, and the
result is inconclusive. A wide spread alone does not void the verdict: noise
grows with the size of the change, so a large regression that every round
reproduces still fails.

## Run a suite

From the repository root and a prepared TokenSpeed kernel environment, run the
revision-local worker:

```bash
python3 -m tokenspeed_kernel.benchmark.ci \
  --suite tokenspeed-kernel/benchmarks/amd/gfx950.json \
  --revision "$(git rev-parse HEAD)" \
  --output /tmp/tokenspeed-kernel-result.json
```

On AMD, a direct worker run profiles the measured graph replays with Proton and
adds a per-case diagnostic summary to the result JSON. It reuses launch metadata
from the final eager warm-up to calculate per-kernel TFLOP/s. To disable it,
use `--profiler none`. Automated CI explicitly selects no profiler so
its regression measurements stay as close to production execution as possible.
Repeated launches with the same runtime kernel name appear as one combined
kernel entry in the summary because Proton groups them in graph-replay profiles.
`--case-filter REGEX` selects expanded case IDs with `re.search`; repeat the
option to match any expression. For example, `--case-filter '_0$'` selects the
first expanded combination for each parameterized case.

Run a complete base/candidate comparison from the repository root:

```bash
python3 test/ci_system/kernel_benchmark_ci.py \
  --base-ref <target-commit> \
  --candidate-ref <candidate-commit> \
  --output-dir /tmp/tokenspeed-kernel-benchmark \
  --measurement-rounds 3
```

`--measurement-rounds` is the total number of rounds for cases that the first
round finds outside their budgets. It must be odd so that a median round
exists; `1` reports first-round verdicts without re-measuring.

The default comparison creates separate worktrees and virtual environments for
the two revisions, installs each revision's vendor-specific kernel requirements,
and on NVIDIA builds `tokenspeed-kernel` in editable mode inside each worktree.
To reuse an already prepared environment during local development, use
`--environment-mode current` (on NVIDIA this skips the per-revision builds, so
only cases that do not require prebuilt CUDA libraries can run; a full sm100
comparison requires the default `venv` mode).

The output directory contains revision-local JSON results and logs, setup logs,
the structured comparison, and a Markdown summary. When the merge base does not
contain the suite, the comparison degrades to a candidate-only bootstrap
because no compatible baseline exists.

For more information about GitHub Actions triggers, artifacts, pull request
comments, and runner setup, see the
[CI documentation](../../test/ci/README.md#registration-level-kernel-benchmarks).

## NVIDIA SM100 suite

`nvidia/sm100.json` targets B200 and GB200 (`vendor` `nvidia`, `arch` `10.0`).
Its case IDs start with `nvidia.sm100.`, followed by the model, family, and
mode. The cases keep the model shapes of the gfx950 suite without its Gluon
registrations, IDs, and policies. A case belongs in this suite only when SM100
resolves it to an NVIDIA-capable kernel; a case that would time a PyTorch
reference stays out.

The `NVIDIA Kernel Benchmark` workflow and `K8s Dispatch` run this suite
manually. The base/candidate comparison prepares CUDA or ROCm environments
according to the selected suite's vendor; in the default `venv` mode on NVIDIA,
it compiles `tokenspeed-kernel` in editable mode inside both worktrees
(requiring `nvcc` and adding build time). Because `--environment-mode current`
leaves both worktrees without the compiled CUDA libraries, only cases that need
no prebuilt CUDA library can run in that mode, and a full sm100 comparison
requires the default `venv` mode. For a local run on a B200 or GB200 node, use
an environment built for the checked-out revision:

```bash
python3 -m tokenspeed_kernel.benchmark.ci \
  --suite tokenspeed-kernel/benchmarks/nvidia/sm100.json \
  --revision "$(git rev-parse HEAD)" \
  --case-filter '^nvidia\.sm100\.dsv41_flash\.' \
  --output /tmp/tokenspeed-kernel-sm100-result.json
```

Omit `--case-filter` to run every group. For each case, check that `status` is
`success`, that `registration_name` is the intended NVIDIA kernel, and that
`correctness` passed where the case validates. On other hardware every case
reports `environment_invalid` without timing.

The regression limits in this suite are placeholders, not measurements. Before
a pull request gate uses them, run the suite in several separate processes of
one revision on the gating hardware, and set each case's limits and the suite's
`min_regression_absolute_us` from the process-to-process spread of the medians.
