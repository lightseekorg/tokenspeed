# Run a sampling audit

[Sampling Verifier](../README.md)

An audit has three stages. The host prepares questions, a device runs the sampler, and the host uses Lean to grade the observations. You can run all three locally or send just the execution step to another machine.

## Choose a starting plan

| Plan | What it runs |
|---|---|
| [CPU suite](../plans/cpu.json) | PyTorch examples across all eight contracts |
| [Logits](../plans/logits.json) | Top-K and Top-P with the actual rounded logits as the reference input |
| [NVIDIA CUDA](../plans/cuda.json) | Installed TokenSpeed kernels, including two chain depths and native Gumbel frequency tests |
| [Ascend](../plans/ascend.json) | Installed TokenSpeed probability, filter and target-only chain kernels |
| [Blind search](../plans/blind.json) | CUDA inverse CDF without a schedule or a known failing row |

The host needs Lean, Lake and Python 3.11+. Install Z3 on the host for solver-guided queries. The execution machine needs Python 3.11+, PyTorch and the selected adapter's dependencies. Run commands from `test/verifier/sampling/`. Use a fresh output directory for each experiment.

## Define the contract and the device

Save this example as `small.json`. A plan file may also contain a JSON array of such objects.

```json
{
  "algorithm": {"name": "cdf"},
  "domain": {"sizes": [32, 4096, 32768], "bits": 25, "input": "fp32"},
  "budget": {"grid": 1},
  "kernel": {"adapter": "torch", "device": "cpu"}
}
```

| Field | Decision |
|---|---|
| `algorithm` | Which contract applies? A CDF plan can include a [schedule](schedule.md) for generating model witnesses. The adapter still has to run each input. |
| `domain` | Which vocabulary sizes and values are legal? Probability rows have denominator `2^bits`, with `bits` from 24 to 40. They must sum to one and be exactly representable in `input`, one of `fp32`, `fp16` or `bf16`. |
| `budget` | Optional. Omit it or use `null` for [measurement mode](validation.md#measure-without-a-budget). With an explicit limit, `grid` counts steps of 2⁻²⁴. Filters also require `tv_ppm` for total variation and normalization error in parts per million. |
| `kernel` | Which function and device should run? `torch` uses ordinary PyTorch arithmetic. Lean computes the reference separately. Only load adapters you trust. |

For `cdf`, `topk` and `topp`, `representation = logits` converts each positive weight to its centered log probability, rounds to the input format, and masks zeros. The checker uses the actual rounded values. Its [integer exponential enclosure](../ExpInterval.lean) has a [real-valued proof](../theory/Sampling/ExpBounds.lean) for centered scores from −64 to 0.

For `gumbel` and `counts`, replace `bits` and `input` with `weights`, a list of positive integer weights from 1 to 8. The generator varies their positions. Each vocabulary must have room for all live tokens.

## Run locally

```sh
python3 -m tools.audit run small.json out/small --seed 17 --steps 32 --shrink 32
python3 -m tools.audit verify out/small
```

Read `out/small/report.md` and the [verdict guide](validation.md). The audit can return 2 when it finds an error. The replay should still succeed if the archived findings are reproducible.

## Split execution across machines

Use the same verifier revision on both machines. The following commands use the small CPU example to show the transfer. Replace `small.json` with a hardware plan when the device is available.

**On the host**, generate the plan and keep the complete output directory.

```sh
python3 -m tools.audit prepare small.json out/staged
```

**On the worker**, place the same `tools/` directory at the workspace root and copy `out/staged/plan.json` to the same relative location. Run from that root. This step does not require Lean, Lake or Z3.

```sh
python3 -m tools.audit execute out/staged
```

**Back on the host**, copy `trace.jsonl` and `receipt.json` from the worker into the original `out/staged/` directory. Keep the original `plan.json` and any solver artifacts.

```sh
python3 -m tools.audit finish out/staged
python3 -m tools.audit verify out/staged
```

To rescore frozen measurements, use `finish out/staged --contract revised.json` on the first grading pass. The replacement plan may change budgets, Top-P tie handling and Min-P multiplication. The device, adapter, domain and other algorithm parameters must match. For an already graded run, copy `plan.json`, `model-*`, `trace.jsonl` and `receipt.json` into a fresh directory first.

The [plan validator](../tools/problems.py) checks the supported fields. Set `--timeout-ms` to control the per-query Z3 timeout. The default is 20,000 ms.

## Choose the contract

| Name | Inputs and decision rule |
|---|---|
| `cdf` | Return the first item whose cumulative mass strictly exceeds the draw. Measure displacement along the probability axis. |
| `topk` | Keep the highest `k` positive scores, breaking ties by smaller ID. |
| `topp` | `p` is a numerator over 2²⁴. Omit it to explore cutoffs. `ties = prefix` keeps the shortest crossing prefix. `ties = all` keeps every tie at the boundary. |
| `minp` | `m` is a multiplier numerator over 2²⁴. `multiply = exact` compares against the exact product. `multiply = fp32` rounds the product once. |
| `gumbel` | Inject one uniform draw per live token. Compare integer powers to determine the winner. The budget bounds the maximum change per coordinate needed to make the observed winner possible. |
| `reject` | Given a draft law q and target p, accept a proposal when u × q < p at its ID. Sample from the positive residual on the first rejection or the bonus row after full acceptance. |
| `target` | Use a point-mass proposal. Accept when u ≤ p at the proposed ID. For both chain contracts, `depth` counts draft tokens and the verification width is `depth + 1`. |
| `counts` | Collect `samples` draws. A supplied budget requires `tv_ppm` and family significance `alpha_ppm`. Omission gives a 99% simultaneous interval. For dependence between positions use [stream checks](streams.md). |

Top-P defaults to `prefix` and Min-P to `exact`. Match the rule to the kernel before interpreting discrepancies. Under `all` or `fp32`, the audit also grades the same outputs against the alternative `prefix` or `exact` rule. It saves that comparison in `ideal-grades.json`. Only the declared contract determines the audit verdict.

## Search without solver hints

The following command runs the NVIDIA adapter. To try the same search on your CPU, substitute `small.json` for the device plan.

```sh
python3 -m tools.audit run plans/blind.json out/blind --blind --seed 17 --steps 4096 --shrink 128
```

`--blind` disables solver guidance. The search samples normalized partitions and tails, moves mass between tokens, changes positions and perturbs draws near boundaries. It uses no kernel source, tile size or expected failure ID. Guided searches can also place a solver witness into multiple zero-padded layouts. Device observations determine the final evidence.

After initial probes for the requested sizes, the worker attempts up to `--steps` exploration rounds per group. Python scores help choose parents for mutation. Lean grades the measured results. Reduction attempts can shrink the vocabulary within the declared domain, merge weights or simplify draws. The report labels a reduction successful only if it preserves the route and Lean failure class, lowers the cost and reproduces consistently. The resulting witness may still have smaller variants.

Frequency tests use a predetermined set of comparisons. They do not select later distributions from earlier counts. The [statistical checks](validation.md) assume independent, identically distributed draws per distribution.

## Connect a kernel

For an existing inverse CDF function, set `"interface": "sample"` and `"adapter": "your_module:sample"` in `kernel`. Each call to `sample(probs, coins)` receives FP32 tensors of shapes `[1,V]` and `[1]`. Return one `int32` or `int64` ID of shape `[1]` on that device.

For the general interface, set `"adapter": "your_module:measure"`. The callable `measure(problem, *, device, dtype, seed)` receives the question without the reference answer or error budget. Return a dictionary containing `ids`, `mass` and a nonempty `route` string identifying the implementation.

| Field | Encoding |
|---|---|
| `weights` | Runs of `[length, value]`. Probability values are numerators over 2⁴⁰. For `logit_` problems, zero marks a masked item and positive v represents −(v−1)/2¹⁴⁹. Gumbel and counts use integer weight ratios. |
| `coins` | Numerators from 1 to 2²⁴−1 over 2²⁴. Gumbel draws follow increasing live token ID. The final draw of a chain is separate from the acceptance draws. |
| `param` and `chain` | `param` carries the cutoff, K, multiplier or sample count. Each chain step supplies `p`, `q`, `draft` and `coin`. |
| `ids` | A one-element list for CDF or Gumbel. For chains, the accepted prefix followed by the final draw. For filters, strictly increasing retained IDs. For counts, one count per live ID in increasing order plus a final forbidden-token count, including zero. |
| `mass` | For filters, actual probabilities multiplied by 2¹⁴⁹ as integers aligned with `ids`. The helper `tools.adapters.filtered` performs this conversion. Probability filters may return an empty list for membership alone. Logit filters require weights. All other algorithms return an empty list. |

The optional [TokenSpeed adapter](../tools/targets.py) targets [revision 1dbb5ce7c](https://github.com/lightseekorg/tokenspeed/tree/1dbb5ce7ca15d2336f580cb77b9f53811701ec76). Install the matching kernels and native libraries separately. CUDA chain checks use that revision's dispatch predicate. Ascend Top-K and Top-P consume logits. Use `counts` for the CUDA Gumbel kernel with internal randomness. Inspect the recorded routes and confirm the actual device dispatch when changing versions.
