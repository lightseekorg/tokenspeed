# Read an audit report and replay the evidence

[Sampling Verifier](../README.md)

A report answers two different questions. Did any observation violate the declared contract? Can someone else reproduce the judgment from the archive? The first question determines the audit exit code. The second determines whether `verify` succeeds.

## Read the exit code first

| Exit | `tools.audit run`, `finish` or `recorded` |
|---|---|
| 0 | No checked constraint failed and no result remains unresolved. A measurement without a budget makes no numerical acceptance claim. |
| 1 | The run failed. Check input validity, device availability, file integrity and proof errors. A report may be missing. |
| 2 | At least one hard violation, numerical overrun or statistical overrun occurred. Check `incomplete` in `report.json` for additional unresolved results. |
| 3 | No definite failure, but at least one result is inconclusive. Causes include a solver timeout, an interval straddling a boundary, an unstable repeat or a model witness that could not be placed in the device domain. |

For example, the [CPU suite](../plans/cpu.json) can return 2 and the subsequent `verify` can return 0. The replay reproduced the failures recorded by the audit.

## Interpret the verdict

| Verdict | Meaning |
|---|---|
| `EXACT` | The checker found exact agreement on the checked quantities. |
| `DEVIATION`, `STAT_MEASURED` | A numerical difference or an empirical interval was measured without an acceptance limit. |
| `WITHIN` | The output meets the configured tolerances. |
| `OVER` | A numerical bound exceeds its budget. Check the chosen tie and rounding policies before diagnosing a defect. |
| `NO_SUPPORT` | A token with zero weight or a masked token was selected. A positive grid budget never permits this. |
| `INVALID`, `BAD_PREFIX`, `BAD_BRANCH`, `UNREACHABLE` | The result is malformed, the accepted prefix is wrong, or no legal decision can produce that result under the contract. |
| `BAD_MASS` | The returned filter weights violate the normalization budget. Comparing only normalized ratios could hide this. |
| `UNRESOLVED` | The numerical enclosure cannot settle the decision. |
| `STAT_WITHIN`, `STAT_OVER`, `STAT_INCONCLUSIVE` | The statistical confidence interval lies inside, outside, or across the budget. |

Read the primary and follow-up columns separately. Primary observations include generated inputs and mutations. Follow-ups include reduction attempts and repeated measurements. Search concentrates on difficult regions, so the fraction of failing probes cannot estimate production failure rates.

## Measure without a budget

Omit the entire `budget` object or use `null`. For `recorded`, omit `--grid`. For a standalone `grade` record, omit both `grid` and `tv_ppm`. Explicit zeros request exact comparison. Empty or partial budget objects are invalid.

The search retains examples with large numerical differences alongside structural failures. The report gives separate `worst` entries for grid displacement, TV and normalization error, when applicable. Each entry identifies a measured row. The maxima can occur on different rows. Hard failures, unresolved results and conflicting repeats are excluded from these extrema. A logit enclosure may only certify a lower bound on the deviation. A nonzero observation certificate rechecks the data and the measurement. It makes no claim of numerical acceptability. For a specified CDF row and schedule, [cover](schedule.md#infer-the-maximum-for-one-row) can also prove an exact maximum over all supported draws.

`rounding` is a diagnostic hypothesis. A matching CDF schedule must fit the physical row. The independent replays try linear and adjacent-pair FP32 sums and a wide accumulator with rounded prefixes. They test unit and scaled targets, direct division and rounded reciprocals where applicable. The logit replay rounds high-precision softmax probabilities to FP32. A clamp or fallback is reported separately. When every probability is an integer multiple of 2⁻²⁴ and the total is one, every subset sum is exactly representable in FP32. An incorrect strict inverse-CDF result in that case needs another explanation beyond ordinary FP32 additions.

An unmatched model leaves the cause open. A successful replay shows compatibility with a computation order. It does not identify the hardware instruction sequence. The Python diagnostics run after Lean grading and cannot change a hard verdict. Frequency reports without a budget use 99% simultaneous intervals under the independent-draw assumption. [Stream checks](streams.md) probe that assumption separately.

## Choose an error budget

First establish what the kernel received. Quantize to the declared input type, fix the filter order and tie policy, and identify the random stream. Compare individual tokens only for implementations using the same mapping from a draw to an outcome. Two samplers can realize the same distribution while mapping a seed to different IDs.

- **Support** is a hard constraint. A tiny positive weight may contain no point on the discrete grid. Its weight is still positive.
- **Grid error** is measured in units of 2⁻²⁴. For an ordered inverse CDF, it is the minimum displacement needed to reach the observed token's interval. A zero residual or fallback alone does not prove a failure.
- **Filter error** includes the distance from the decision boundary and total variation (TV). TV is half the sum of absolute probability differences. For actual filter outputs the checker also tests the mass sum against one. A mask-only adapter lets the checker measure the effect of changing membership using the original weights.
- **Chain error** accounts for acceptance decisions, the first rejection and the residual or bonus draw. An impossible token or an invalid accepted prefix fails independently of the numerical tolerance.
- **Frequency error** uses all positive-weight categories and one combined category for forbidden tokens. Under independent, identically distributed sampling, the Python checker uses simultaneous Hoeffding bounds across categories and planned comparisons. It rounds the interval outwards. A lower bound above budget establishes a statistical overrun. If only the upper bound exceeds budget, the result remains inconclusive. A forbidden hit fails immediately.

The sample budgets are diagnostic settings. Production thresholds require separate calibration. Report both absolute and relative changes for rare tokens. An unmeasured quantity has no error estimate.

## Replay recorded draws

From `test/verifier/sampling/`, expand a small solver example into three layouts, measure them on the CPU, then audit the recorded output. The example needs Python 3.11+, PyTorch, Lean and Lake. It uses an archived solution and does not need Z3.

```sh
mkdir -p out
python3 tools/expand.py examples/fallback/result.json --tile 1024 --radius 16 > out/probes.tsv
python3 tools/replay.py out/probes.tsv out/observed.tsv --device cpu --sampler torch
python3 -m tools.audit recorded out/probes.tsv out/observed.tsv out/replay --grid 1 --label baseline
python3 -m tools.audit verify out/replay
```

The expansions place weights on the left, evenly spaced, and on the right of each tile. Padding preserves their order and exact mass. It can change a hardware reduction tree, so each output needs its own judgment. The standalone replay tool accepts a trusted `module:callable` with FP32 inputs `probs[B,V]` and `coins[B]` and integer IDs `[B]` on the same device.

For a quick probability-only check, run `lake exe samplecheck check out/probes.tsv out/observed.tsv 1`. It returns 2 if any ID is invalid, unsupported or over budget.

### TSV format

Use tabs between columns, no header, and a single input kind per file. Copy the first five fields exactly into each output row and append the sixth.

| Column | Contents |
|---|---|
| 1 | Case label |
| 2 | `prob` for exact FP32 probabilities or `logit` for integer logit drops |
| 3 | Vocabulary size, equal to the sum of the run lengths |
| 4 | Comma-separated `length:value` pairs. For `prob`, value is a numerator over 2⁴⁰. For `logit`, value is an integer from 0 to 64 and denotes its negative. |
| 5 | Comma-separated draw numerators from 1 to 2²⁴−1 |
| 6 | Output only. One zero-based token ID per draw, in order |

A two-token row with equal probabilities illustrates the strict boundary. The last draw equals the first cumulative mass, so it belongs to token 1.

```text
half	prob	2	2:549755813888	1,8388608	0,1
```

## Certify one observed failure

If you already have a measurement, you can skip generation and execution. The [adapter guide](workflow.md) describes the arrays in the record. Save the following single line as `case.json`. It describes a distribution with all mass on token 0 and an observed output of token 1.

```json
{"problem":{"kind":"cdf","weights":[[1,1099511627776],[1,0]],"param":0,"coins":[8388608],"chain":[]},"ids":[1],"mass":[],"grid":1,"tv_ppm":0}
```

```sh
lake exe samplecheck grade case.json
```

`grade` accepts one record per line and exits with code 2 for this case. Use `attest` on a single failing record to generate its proof.

```sh
lake exe samplecheck attest case.json out/one
lake env lean out/one/Witness.lean
```

The certificate proves that the supplied observation violates the specified contract. It makes no claim about the origin of the observation.

## Keep the evidence together

Retain the complete output directory. `report.md` is the human-readable summary. `report.json` records budgets, counts, implementation routes and representative findings. For generated runs, `plan.json`, `trace.jsonl` and `receipt.json` bind the plan to its observations. Imported runs preserve both TSVs.

`measurements.jsonl` and `grades.jsonl` contain the exact records and corresponding Lean verdicts. Each deterministic failure class gets a representative `evidence-*/Witness.lean`. Solver artifacts live in `model-*`. Statistical bounds are computed separately and have no deterministic certificate of a distributional failure.

`verify` recomputes the judgments and regenerates certificates from numeric fields. It checks the file inventory without invoking a device adapter. A digest detects changes relative to a saved inventory. Keep the source revision, build flags, binary digests and actual dispatch information to establish where measurements came from.
