# DeepInfer Triton White-Box PTX Verification (Lean 4.37 + Lachesis)

End-to-end white-box PTX verification of all **11 NVIDIA Blackwell (`sm_103a`, `enable_fp_fusion=False`) DeepInfer Triton kernel instantiations** (`ptx_nofuse/*.ptx`) using Lean 4.37.0, [Lachesis `b8e726c`](https://github.com/builtin-pb/Lachesis/tree/b8e726c91b202bf1ec0018fac19bfa127c65c0a2), and the hardware-agnostic Layer-2 `Sampling.*` theory library in [../../theory](../../theory).

## Modules (9 Lean modules, 10,036 LOC)

| Module | Covered PTX Kernels | Key Verified Properties |
|---|---|---|
| `TritonCommon.lean` | Shared kit | `Triton.Certified` (`decodeKernelText`, `sm_103a`, `.reqntid 128`, `unfused = 0`, `guardedUni = 0`), instruction census, straight-line projection |
| `TritonDrawPhilox.lean` | `draw_kernel_wide_{false,true}.ptx` | Narrow (`3*pos`) & wide (`3*pos+2`) stream disjointness, retry back-edge `counter += 1` without mutating `seq`, rejection-modulo cutoff uniformity |
| `TritonDrawGrouped.lean` | `group_mass_kernel.ptx`, `grouped_draw_kernel.ptx` | Exact `_fixed` Q31 quantization, `uint32 → int64` zero-extension, padded-slot masking (`80` active + `48` zero-pad), two-level refinement, positive-weight support (`grouped_ordinary_positive_weight`), and the inlined rejection-modulo cutoff, retry latch and remainder of the draw (`grouped_cutoff_uniform`, `groupedLatch_eval`, `groupedRem_eval`) |
| `TritonDrawPairing.lean` | `tree_kernel.ptx`, `slot_kernel.ptx` | Signed `int64` height-tree ticket & 11+7 descent refinement to `Sampling.Pairing.descend`, exact target marginal preservation, unified accept/reject positive target support (`triton_verify_both_branches_positive_target`) |
| `TritonMath.lean` | Shared math | Dekker/Knuth compensated `_fma` (`enable_fp_fusion=False`), exhaustive Q23 `_exp` table bounds, scalar `_log`, capped `_prob_weight`, butterfly/tile bijections, explicit `DivFullErrorEnvelope` |
| `TritonTransformLSE.lean` | `lse_kernel.ptx`, `filter_stats_kernel.ptx` | Exact sole `approx` isolation (`lse_kernel` PC 15 `div.full.f32`), zero `approx` in `filter_stats_kernel`, log epilogue windows, row TV bound |
| `TritonTransformQuantile.lean` | `quantile_parts_kernel.ptx`, `probabilities_kernel.ptx` | Zero `approx`, 4-lane `.f32x2` `_prob_weight`, `uint32 → int64`, 3-level mask selection, `deepinfer_vocab_quantization_bound` (`163840 / 2^31`) |
| `TritonTransformCutoff.lean` | `cutoff_kernel.ptx` (3,231 insns) | Exact `body.length = 3231` flow audit, zero atomics, sole `approx` at PC 2898 (`div.full.f32` via explicit `DivFullSpec`), acyclic CFG, tie-quota stability & mass coverage |
| `TritonEndToEnd.lean` | All 11 `ptx_nofuse/*.ptx` | Master composition (`triton_all11_ptx_hygiene`, `triton_ordinary_end_to_end_tv`, `triton_verify_end_to_end_marginal`, `triton_philox_end_to_end_disjoint`, `triton_negative_controls`, 3 concrete non-vacuity witnesses, `triton_end_to_end_certificate`) |

## Reproduce

Requires Lean 4.37.0 (pinned by [lean-toolchain](lean-toolchain)). `lakefile.toml` links directly to `../../theory` via relative path and pins Lachesis `b8e726c`.

```sh
cd proofs/deepinfer-triton
lake exe cache get
./check.sh
```

Or replay all 9 Triton modules (or all 32 transitive modules including `Sampling.*`) directly with `leanchecker -v`:

```sh
lake env leanchecker -v \
  TritonCommon TritonDrawPhilox TritonDrawGrouped TritonDrawPairing \
  TritonMath TritonTransformLSE TritonTransformQuantile TritonTransformCutoff \
  TritonEndToEnd
```

## Explicit TCB boundaries

- Inputs are the 11 B300 `sm_103a` PTX instantiations compiled with `enable_fp_fusion=False` (`ptx_nofuse/*.ptx`); backend compilers below PTX (`ptxas`, AMDGCN, CANN) remain outside the PTX-level model and are guarded by multi-silicon device tests.
- Across all 11 kernels, the only two `approx` instructions (`lse_kernel` PC 15 and `cutoff_kernel` PC 2898 `div.full.f32`) are carried as explicit mathematical hypotheses (`DivFullErrorEnvelope`, `DivFullSpec`), never as axioms.
- Host PyTorch glue (`torch.sort`, `cumsum`, `_local_heights`) and multi-thread reduction harnesses enter through explicit functional preconditions and tile/butterfly bijections.
