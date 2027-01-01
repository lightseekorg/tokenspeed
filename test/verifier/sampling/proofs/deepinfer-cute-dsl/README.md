# DeepInfer CuTe DSL White-Box PTX Verification (Lean 4.37 + Lachesis)

End-to-end white-box PTX verification of the NVIDIA Blackwell (`sm_103a`) DeepInfer CuTe DSL sampling and speculative-verification kernels (`ptx/sample.rn.ptx`, 5,918 instructions; `ptx/verify.rn.ptx`, 6,853 instructions) using Lean 4.37.0, Mathlib `v4.37.0`, and [Lachesis `b8e726c`](https://github.com/builtin-pb/Lachesis/tree/b8e726c91b202bf1ec0018fac19bfa127c65c0a2).

## What is verified (73 Lean modules)

- **Explicit-rounding trust boundary** (`RawText`, `RoundedText`, `VerifyText`, `VerifyRoundedText`, `Rounding`, `MutantText`, `BadScanText`, `Negative`): proves raw unfused PTX fails Lachesis `KernelClaim`, explicit-rounding `.rn.ptx` satisfies `unfused = 0` and `guardedUni = 0` with identical unfused bodies, and strict `>` vs `>=` mutations are rejected.
- **CTA scan, launch contract, tail safety, and Philox bounds** (`Scan*`, `PhiloxBounds`, `ScanExec`, `TailSafe`, `LaunchContract`): verifies CTA shared-memory prefix scan, `LaunchContract` (`DeepInferContract` + non-vacuous `demoTailEntryState`), closed 351-instruction tail safety, exact 32-bit rejection-modulo cutoff uniformity, decoded `seq = 3 * pos` setup (`PC 5655`), retry-loop back-edge `counter += 1` without mutating `seq` (`PC 5778`), and `(seq, counter)` disjointness across narrow and wide modes (`philox_ptx_counter_seq_disjoint`).
- **Filter, quantization, and retained support** (`FilterPTX`, `FilterNorm`, `FilterQuant`, `FilterRadix`, `FilterMinP`, `FilterRetained`): verifies 31-bit fixed-point quantization `weightPTX` against `Sampling.Quantization.units`, 3-pass radix threshold selection, and Min-P filtering.
- **Speculative verification height tree & pairing** (`VerifyPTX`, `VerifyScan`, `VerifyHeights`, `VerifyPaired`): verifies wide 64-bit Philox `seq = 3 * pos + 2` and retry back-edge (`PC 6265..6361`), signed `int64` height-tree overflow freedom (`[-9e18, 9e18]`), two-level sibling climb and signed bisect (`twoLevelPair_correct`), and unified accept/reject positive target weight exclusion (`verify_both_branches_positive_target`).
- **End-to-end refinement & adaptive layout** (`Refinement437.*`, `DSparkVerifyLayout`, `EndToEndGPU`): bridges decoded PTX directly to end-to-end total-variation error (`gpu_filter_scan_tv_end_to_end`), ordinary positive-weight exclusion (`gpu_ordinary_positive_weight`), exact leaf-level identity between `twoLevelPair` and `Pairing.paid` (`twoLevelPair_matches_pairing_paid`, `gpu_verify_twoLevelPair_marginal`), FP32 1-ULP adaptive budget layout (`dspark_layout_ac75157cb`), concrete machine-checked non-vacuity witnesses, and the unified certificate (`unified_gpu_certificate`).

## Reproduce

Requires Lean 4.37.0 (pinned by [lean-toolchain](lean-toolchain)).

```sh
cd proofs/deepinfer-cute-dsl
lake exe cache get
lake --wfail build
./check.sh
```

Or run the standalone kernel replay directly after `lake --wfail build`:

```sh
ALL_MODS=$(find proof -name "*.lean" ! -name "Inspect.lean" ! -name "ScanInspect.lean" \
  | sed 's|^proof/||; s|\.lean$||; s|/|.|g' | sort)
lake env leanchecker -v $ALL_MODS
```

## Explicit TCB boundaries

- Verification operates at the decoded PTX level (`.rn.ptx` with `unfused = 0`), above `ptxas` and GPU microarchitecture execution.
- `ex2.approx` roundoff enters through explicit `ErrorBudget` hypotheses rather than axioms; Philox cryptographic/statistical independence is outside the model.
- `Inspect.lean` and `ScanInspect.lean` are standalone diagnostic scripts (`def main : IO Unit`) excluded from the 73 compiled library modules.
