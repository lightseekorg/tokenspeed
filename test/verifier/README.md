# Verifier

Machine-checked verification for TokenSpeed kernels whose correctness is a discrete decision or an exact integer
computation. Examples are which token is sampled, which candidates survive a filter, which experts a router selects, and
where an index or offset points.

Floating-point accuracy is out of scope: GEMM, attention, norms and collectives. Contracts here state exact laws or
bounded discrete deviations, not numerical tolerances.

## Domains

Each domain is a self-contained directory.

| Directory | Covers | Status |
|---|---|---|
| [`sampling/`](sampling/README.md) | Token sampling and speculative verification: inverse-CDF schedules, Top-K/Top-P/Min-P filters, Gumbel-Max, rejection sampling, random streams, and PTX proofs of the DeepInfer CuTe DSL and Triton samplers | Available |

Candidate domains, not implemented:

- **`routing/`** — MoE router selection (sigmoid-bias and grouped top-k) and the DSA indexer top-k. The question is
  whether a cast, a rounding step or a tie rule can change the selected set.
- **`layout/`** — integer index and layout kernels: routing metadata, packed verify layouts, KV page and slot indices.
  The properties are bijectivity, bounds and overflow.

## Layers

Every domain has the same shape:

1. **Contract:** the exact law a kernel must satisfy, with its budget. It is stated in Lean, with the hardware-agnostic
   laws in the domain's `theory/`.
2. **Model and search:** arithmetic models of candidate implementations, exhaustive checks on fixed inputs, and
   solver-guided counterexample search (`samplecheck` in `sampling/`).
3. **Adapter:** a Python callable that runs a real TokenSpeed kernel on the inputs a plan generates
   (`sampling/tools/targets.py`).
4. **Audit and replay:** plans, reports and archives whose judgments Lean replays (`sampling/tools/audit.py`).
5. **White-box PTX proofs:** Lachesis proofs that the compiled PTX refines the contract (`sampling/proofs/`).

A new domain needs layers 1–4. Layer 5 is for kernels whose correctness must hold for every input.

## Adding a domain

- Create `<domain>/` as its own Lake project, pinned to the same Lean version as `sampling/`. Give it a `verify.sh` that
  builds and replays everything without an accelerator.
- Keep the domain's layout: hardware-agnostic laws in `<domain>/theory/` (Mathlib allowed), kernel adapters in
  `<domain>/tools/`, and plans in `<domain>/plans/`.
- Move shared pieces instead of copying them. When a second domain needs something from `sampling/`, move it to
  `common/` in the same change and make both domains depend on it. Candidates are:
  - `Sampling.IntegerBounds`, `Sampling.Packing` and `Sampling.VerifyLayout`;
  - the Lachesis PTX kit under `sampling/proofs/`;
  - the audit and replay harness in `sampling/tools/`.
- Pin every proven PTX artifact by sha256 next to its proof. For that reason, this directory is excluded from the
  repository's pre-commit hooks. It is offline: no GPU CI job runs it (`test/ci_system/ci_path_filter.py`).

## Running

Each domain runs from its own directory and needs Lean with Lake. Z3 is needed only for solver-guided search. For
sampling:

```sh
cd sampling
./verify.sh            # core models, witnesses and Python tests
./verify.sh --theory   # the Mathlib theory library
(cd proofs/deepinfer-cute-dsl-splitv && lake exe cache get && ./check.sh)
```
