# Sampling Verifier

Sampling Verifier checks whether a token sampler respects its probability distribution under finite-precision arithmetic. It can **test a design before you write a kernel**, search for counterexamples in an existing implementation, or replay device observations offline.

| What you want to know | Where to start |
|---|---|
| Can a proposed reduction or fallback select a forbidden token? | [Describe the arithmetic and check every draw for one row](docs/schedule.md) |
| Can a solver find a row that exceeds my error budget? | [Search the two-level inverse CDF model](docs/model.md) |
| Can a cast or a rounded threshold change the result? | [Explore Top-K, Top-P, Min-P, Gumbel-Max and rejection sampling](docs/selection.md) |
| How do I test my kernel with or without solver hints? | [Run an audit and connect an adapter](docs/workflow.md) |
| Can legal draws still have a biased frequency or repeat too often? | [Check a fixed distribution at three positions](docs/streams.md) |
| Can I discover which outcomes to test without choosing an event first? | [Learn an event and freeze it before confirmation](docs/events.md) |
| What does a failure mean, and can I reproduce it? | [Read verdicts, choose budgets and replay recorded data](docs/validation.md) |
| Where are the real-valued sampling laws and hardware-agnostic error bounds? | [Explore the Mathlib theory library](theory/Sampling.lean) |
| How are compiled CuTe DSL and Triton GPU PTX kernels white-box verified against the math? | [Explore the Layer-1 PTX white-box proofs](proofs/) |

## How black-box event discovery works

```mermaid
flowchart TB
    spec["Define the sampling law<br/>and valid inputs"] --> inputs["Generate test inputs"]
    inputs --> reference["Compute the reference<br/>distribution"]
    inputs --> kernel["Run the kernel to collect<br/>discovery samples"]
    reference --> learn["Lean selects the event<br/>with the largest gap"]
    kernel --> learn
    learn --> freeze["Freeze the selected event"]
    freeze --> confirm["Test the event on<br/>independent samples"]
    confirm --> result["Statistical decision<br/>and Lean certificate"]

    classDef focal fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    class learn focal
```

The discovery samples determine which outcomes to test. For example, Lean can select a set of token pairs that occur together more often than independence predicts. Freeze that set before collecting fresh draws from the same input distribution. The [event guide](docs/events.md) shows how to run `learn`, `check` and `verify` and explains what the certificate covers.

## Start with five tokens

Install [Lean and Lake](https://lean-lang.org/install/). The [toolchain file](lean-toolchain) pins Lean 4.37.0. Run the following commands in `test/verifier/sampling/`. Give each run a fresh output directory.

```sh
lake build
lake exe samplecheck cover examples/grid/plan.json examples/grid/weights.json out/covered
lake env lean out/covered/Witness.lean
```

The [input row](examples/grid/weights.json) has weights `[33554428, 1, 1, 2, 0] / 2²⁵`. A draw is an integer `k` divided by 2²⁴, with both endpoints excluded. For this row and [schedule](examples/grid/plan.json), Lean proves that **all 16,777,215 draws** select a positive-weight token within one grid step of its reference interval.

Now change only the fallback used when a tile wins but no local prefix crosses the target.

```sh
lake exe samplecheck cover examples/grid/row-end.json examples/grid/weights.json out/failed
```

Expect **exit code 2** and `NO_SUPPORT`. At `k = 16777215` the model returns token 4, whose weight is zero. The correct token is 3. A grid budget cannot excuse an impossible outcome. Both runs save a Lean certificate. Each certificate applies to the stated model and inputs.

## Audit an implementation

Leave out `budget` to search for large observed errors and compare the most extreme cases with candidate rounding models. Zero probability and invalid outputs still fail. An explicit budget of zero requests exact comparison. See [measurement mode](docs/validation.md#measure-without-a-budget).

The [CPU suite](plans/cpu.json) requires Python 3.11+, PyTorch and `z3` on your `PATH` in addition to Lean and Lake. Development used Z3 5.5.0.

```sh
python3 -m tools.audit run plans/cpu.json out/cpu
```

Open `out/cpu/report.md`. The suite deliberately tests numerical boundaries and may exit with code 2. The [verdict guide](docs/validation.md) distinguishes hard failures, budget overruns and inconclusive results.

To regenerate the judgments and certificates from the recorded values, run the following command even if the audit found a failure.

```sh
python3 -m tools.audit verify out/cpu
```

A successful replay means the archive agrees with the recomputed results. The original findings stay in the report.

For hardware runs, choose a [CUDA](plans/cuda.json) or [Ascend](plans/ascend.json) plan. The [workflow guide](docs/workflow.md) covers custom adapters, remote execution and a [blind search](plans/blind.json) that uses device feedback without solver hints. A device certificate checks the supplied observations. Proving that a compiled kernel implements a particular model is a separate obligation.

## Mathlib theory library

The optional [Mathlib project](theory/) (Lean 4.37.0, exported from [theory/Sampling.lean](theory/Sampling.lean)) provides a hardware-agnostic mathematical truth library for token sampling and speculative verification:

- **Real-valued laws and bounds**: `Sampling.CDF`, `Sampling.Filters`, `Sampling.Laws`, `Sampling.GumbelRace`, `Sampling.ExpBounds`, `Sampling.Events` — exact inverse CDF, Top-K/Top-P/Min-P/softmax, rejection and Gumbel-Max laws, exponential interval enclosures, and event-discovery bounds.
- **Quantization, selection and TV error budgets**: `Sampling.FixedSelection`, `Sampling.TwoLevel`, `Sampling.Quantization`, `Sampling.MinP`, `Sampling.Boundaries`, `Sampling.Bridge`, `Sampling.ErrorBudget`, `Sampling.EndToEnd`, `Sampling.Packing`, `Sampling.Composition` — 31-bit fixed-point quantization error, dyadic Min-P and threshold enclosures, strided two-level group/slot packing, and end-to-end total-variation error composition across selectors.
- **Speculative pairing, integer bounds, adaptive verify layout, and multi-CTA Split-V**: `Sampling.Pairing`, `Sampling.Marginal`, `Sampling.IntegerBounds`, `Sampling.VerifyLayout`, `Sampling.SplitV` — height-tree speculative pairing and target-marginal preservation, 32-bit/64-bit integer and rejection-modulo uniformity bounds, binary32 RNE survival monotonicity, sort-key prefix closure, packed CSR layout bijections, and deterministic multi-CTA Split-V invariants (contiguous chunk sums, `P`-way privatized histogram merges, per-group chunk totals equivalence, chunked online softmax, `-22.0` exp-skip soundness with 50% `ex2.approx` headroom, chunk-max threshold skip, and 3-mode tie-break exclusive prefix equivalence).

White-box kernel verification backends (CUDA/PTX, Triton, Ascend) can import `Sampling` or individual `Sampling.*` modules directly to connect decoded kernel behavior to these distributional, integer, and layout theorems.

## Layer-1 white-box PTX proofs

The [proofs/](proofs/) directory contains three complete Layer-1 white-box PTX verification bundles built on Lean 4.37.0 and [Lachesis `b8e726c`](https://github.com/builtin-pb/Lachesis/tree/b8e726c91b202bf1ec0018fac19bfa127c65c0a2):

- **[proofs/deepinfer-cute-dsl/](proofs/deepinfer-cute-dsl/README.md)** (73 Lean modules): decodes and verifies the NVIDIA Blackwell (`sm_103a`) DeepInfer CuTe DSL single-CTA kernels (`sample.rn.ptx`, 5,918 instructions; `verify.rn.ptx`, 6,853 instructions) end to end — explicit rounding hygiene, CTA scan, Philox rejection-modulo & `(seq, counter)` disjointness, 3-pass radix / Min-P filtering, signed `int64` height-tree speculative pairing (`twoLevelPair_matches_pairing_paid`), positive-weight exclusion, and adaptive FP32 layout verification.
- **[proofs/deepinfer-cute-dsl-splitv/](proofs/deepinfer-cute-dsl-splitv/README.md)** (21 Lean modules): decodes and verifies all 12 distinct Blackwell (`sm_103a`) DeepInfer CuTe DSL deterministic multi-CTA Split-V kernels (`10 sample + 10 verify` pure-CTA launches, zero `grid.sync`, zero `atom.global`, `CHUNK_V = 16,384`, `S = 10` splits, 2-way digit-0 smem privatization), linking directly to `../../theory` (`Sampling.SplitV`, `Sampling.EndToEnd`, `Sampling.Marginal`) — proving all-20 PTX hygiene & Lachesis memory isolation, `-22.0f` unconditional-count skip across all 3 histogram passes, 3-mode tie-break exclusive prefix, `part_q` CFG post-dominance, `int64` `row_offset` non-overflow (`> 2^31`), ordinary TV bounds, exact speculative target marginal preservation, and batch-size and tiling invariance of the split geometry and row addressing.
- **[proofs/deepinfer-triton/](proofs/deepinfer-triton/README.md)** (9 Lean modules, 10,036 LOC): decodes and verifies all 11 Blackwell (`sm_103a`, `enable_fp_fusion=False`) DeepInfer Triton kernel instantiations (`ptx_nofuse/*.ptx`), linking directly to `../../theory` (`Sampling.*`) via repo-relative Lake dependency — proving all-11 PTX hygiene (exact isolation of the sole 2 `div.full.f32` sites as explicit hypotheses), ordinary end-to-end TV bounds & positive-weight support, speculative verify target marginal preservation & both-branch positive target support, multi-round Philox disjointness, negative controls, and concrete non-vacuity witnesses.

```sh
# Build and replay the single-CTA CuTe DSL white-box bundle (73 modules)
(cd proofs/deepinfer-cute-dsl && lake exe cache get && ./check.sh)

# Build and replay the multi-CTA Split-V CuTe DSL white-box bundle (21 modules + ../../theory)
(cd proofs/deepinfer-cute-dsl-splitv && lake exe cache get && ./check.sh)

# Build and replay the Triton white-box bundle (9 modules + ../../theory)
(cd proofs/deepinfer-triton && lake exe cache get && ./check.sh)
```

## Check the project

```sh
./verify.sh
```

This rechecks the core Lean modules, archived witnesses and Python tests on the host. Check the test summary for skips if Z3 or PyTorch is unavailable.

To build and replay the Mathlib theory library with `leanchecker`, prepare its cache before the first run.

```sh
(cd theory && lake exe cache get)
./verify.sh --theory
```
