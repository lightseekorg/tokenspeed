# Check a sampling design before writing a kernel

[Sampling Verifier](../README.md)

Use a **schedule** to specify the arithmetic of a tiled inverse CDF sampler. You can simulate a particular draw, prove a budget for every draw on a fixed row, or ask a solver to find a failing row. These commands use your description of the arithmetic. To test an implementation without specifying its internals, use a [black-box audit](workflow.md).

Run the commands from `test/verifier/sampling/` with Lean and Lake installed. Only the search step needs Z3.

## Compare two fallback policies

The [five weights](../examples/grid/weights.json) are integer numerators with denominator 2²⁵. Compare the [last positive token in the tile](../examples/grid/plan.json) with the [last index in the row](../examples/grid/row-end.json).

```sh
lake build
lake exe samplecheck cover examples/grid/plan.json examples/grid/weights.json out/positive
lake env lean out/positive/Witness.lean
```

`ALL_COINS` means Lean proved both properties for every integer `1 ≤ k < 2²⁴`. The output has positive original weight and its displacement is at most the configured budget.

```sh
lake exe samplecheck cover examples/grid/row-end.json examples/grid/weights.json out/row-end
```

This run exits with code 2. The output has `status = CERTIFIED` and `verdict = NO_SUPPORT`. At the largest legal draw the tile mass crosses the target, but its last rounded prefix only equals the target. The fallback returns token 4. Its weight is zero, so even a one-step budget cannot admit it.

To inspect that draw, write one JSON object per line. The standalone `cover` command takes just the weights array. The `simulate` command also needs the draw numerator `k`.

```sh
printf '%s\n' '{"weights":[33554428,1,1,2,0],"k":16777215}' > rows.jsonl
lake exe samplecheck simulate examples/grid/row-end.json rows.jsonl
```

The trace reports `observed`, `reference`, `gap`, `block`, `fallback` and `status`. Divide `total` by 2ᴮ and `target` by 2⁽ᴮ⁺²⁴⁾ to recover their physical values.

## Describe the arithmetic

All fields are required for a standalone schedule. The example below uses a unit target to keep the search small. Save it as `unit-plan.json`.

```json
{
  "size": 5, "tile": 5, "bits": 25,
  "input": "fp32", "cast": "fp32", "reduce": "fp32", "scan": "fp32",
  "reduction": "tree", "prefix": "linear", "target": "unit",
  "fallback": "row_end", "budget": 1
}
```

| Field | Meaning |
|---|---|
| `size`, `tile` | Vocabulary size and tile width. Any width from 1 through `size` is valid. A short final tile uses only its remaining entries. |
| `bits` | Denominator exponent B, from 24 to 40. Nonnegative integer numerators must sum to 2ᴮ. |
| `input`, `cast` | Each probability must be exactly representable in `input`. The sampler then converts it to `cast`. |
| `reduce`, `scan` | Formats for tile masses and local prefixes. Each stage converts its operands and rounds each addition. |
| `reduction`, `prefix` | `linear` adds left to right. `tree` combines adjacent pairs and carries an unpaired tail forward. Each tree prefix reduces only the entries in that prefix. |
| `target` | `unit` uses k/2²⁴. `scaled` multiplies that value by the computed total and rounds the product once to FP32. |
| `fallback` | On a local miss, `last_positive` picks the last token with positive post-cast weight in the winning tile. `row_end` picks the final vocabulary index. |
| `budget` | Optional maximum integer displacement along the probability axis. The support check always applies. |

The four format fields accept `fp32`, `fp16` and `bf16`. The model uses round-to-nearest, ties-to-even, including FP16 subnormals. It models finite, nonnegative probabilities and preserves subnormals. It does not model NaNs or hardware flush-to-zero modes.

Tile masses accumulate left to right in `reduce` precision. The sampler selects the first tile whose cumulative mass strictly exceeds the target. If none crosses, it uses the last tile with positive mass. If every tile mass vanishes, the interpreter starts with tile zero.

The sampler converts the preceding tile mass sum to `scan` precision, adds it to each local prefix, and rounds. The first post-cast positive item whose resulting prefix strictly exceeds the target wins. The [two-level model](model.md) instead subtracts the preceding mass from the target. The two expressions agree in real arithmetic and can round differently.

## Infer the maximum for one row

Omit `budget` or use `null` in the plan. `cover` examines the endpoints of each nonempty interval on which the model emits the same token. A zero-weight output takes priority. Otherwise the certificate proves an upper bound for every legal draw and exhibits a draw attaining it. Read `max_grid` and `k` in `result.json`. The bound applies to those weights and that schedule only.

`simulate` labels a numerical discrepancy `DEVIATION` in this mode. `synthesize` searches across rows for a discrepancy, maximizes over the proposed row's draws and asks for strictly larger displacements while solver time remains. A support violation terminates this search. A certified witness remains a lower bound on the worst case across rows, even if a later query times out.

## Search all weights in a bounded domain

```sh
lake exe samplecheck synthesize unit-plan.json out/search 20000 17
```

The last two arguments give the Z3 timeout in milliseconds and the seed. The compiler emits quantifier-free linear integer arithmetic. It encodes either a zero-weight output or a displacement beyond budget as a failure. For a scaled target, the 24 bits of `k` select constant multiples of the total. This keeps the product exact until rounding.

After a `CERTIFIED` result, regenerate the certificate from its numeric fields.

```sh
lake exe samplecheck reprove out/search out/rechecked
```

`synthesize` returns 0 for a certified witness or a solver result of `UNSAT`. Check `result.json` to distinguish them. `UNKNOWN` returns 3 and can indicate a timeout. An invalid input or certificate error returns 1. Neither solver outcome establishes a general Lean proof.

## Why checking intervals covers every draw

For fixed weights, [Schedule.lean](../Schedule.lean) builds a decision tree of comparisons between a monotone target and constant thresholds. Individual rounded prefixes can decrease. The proof only needs monotonicity in the draw.

[GridCover.lean](../GridCover.lean) proves that FP32 target rounding is monotone. At each branch the checker validates the proposed split at its two neighbors. Every draw in a leaf interval returns the same token. Positive weight and the displacement bounds at the two endpoints establish the contract throughout the interval.

[The example certificate](../examples/grid/Witness.lean) applies `Schedule.all_coins` to one row and one schedule. Other rows, arithmetic schedules and device binaries require separate evidence.
