# DeepInfer Split-V CuTe DSL White-Box PTX Verification (Lean 4.37 + Lachesis)

End-to-end white-box PTX verification of all **12 distinct NVIDIA Blackwell (`sm_103a`) DeepInfer CuTe DSL deterministic multi-CTA Split-V kernels** across all **20 pure-CTA stream launches** (`10 sample + 10 verify`, `V = 163,840`, `CHUNK_V = 16,384`, `S = 10` splits, `G = 2,048` groups, `slots = 128`, `row_tile = 2,048`, 2-way digit-0 smem privatization, zero `grid.sync`, zero `atom.global`) using Lean 4.37.0, [Lachesis `b8e726c`](https://github.com/builtin-pb/Lachesis/tree/b8e726c91b202bf1ec0018fac19bfa127c65c0a2), and the hardware-agnostic Layer-2 `Sampling.*` theory library in [../../theory](../../theory) (including `Sampling.SplitV`).

## Modules (21 Lean modules, 6,998 LOC)

| Module | Covered PTX Kernels | Key Verified Properties |
|---|---|---|
| `SplitVText/*.lean` (14 modules) | Shared kit + all 12 `.rn.ptx` entries + `DrawSampleRaw` | `SplitV.Certified` (`decodeKernelText`, `sm_103a`, `.reqntid (256, 1, 1)`, `unfused = 0`, `guardedUni = 0`), opcode hygiene predicates (`atom.global = 0`, `grid_sync = 0`, `div.approx = 0`, closed CFG) |
| `SplitVPTX.lean` (122 LOC) | All 10 `sample` + 10 `verify` launches + raw negative control | `splitV_all_entries_hygiene` across all 20 launches; zero atomics and zero approx ops in `drawSample`/`drawVerify`; raw `.ptx` negative control `drawSampleRaw_rounding_control` (`warned.unfused = 1`, `∀ C, ¬ KernelClaim`) |
| `SplitVNorm.lean` (482 LOC) | `00_norm_chunk.rn.ptx` (1,354 insns) | Zero `nctaid.x`, exact IEEE-754 `div.rn`, 64-bit `logits + 655360 * global_row` (`> 2^31` witness), split guard `split > 9`, disjoint epilogue stores, bridge to `Sampling.SplitV.chunk_online_softmax_exact` and `Sampling.ErrorBudget.row_bound` |
| `SplitVRadix.lean` (618 LOC) | `01..06_radix_{hist_chunk,reduce}_d{0,1,2}.rn.ptx` | Zero `nctaid.x`, 1-pass automaton over all 192 unrolled elements / 384 shared atomics proving `-22.0f` skip skips only `masses` (+8192) while preserving `counts` (+0), `0xC1B00000 = -22.0` + `exp_skip_mass_zero_approx`, 2-way digit-0 priv smem merge (`privatized_hist_merge_exact`), `upper*k` skip, Min-P-only floor (`FLAG_NEED_MINP=16`), 10+11+11 descending `sortableKey` bijection |
| `SplitVRetained.lean` (536 LOC) | `07_retained_chunk.rn.ptx`, `08{s,v}_write_totals_chunk_{sample,verify}.rn.ptx` | NaN-safe `chunk_max < threshold` skip (`chunkMax_lt_threshold_zero`), `kept_eq = min(take, total_eq)` (`retained_mass_clamped_eq`), 3-mode tie-break + `bcast_i32[4]` WAR-free `cut` slot, full 3,709-insn CFG post-dominance proving `part_q` always runs unless `masked ∨ verify == 0`, `_weight` cap `2147483647`, 10-split `part_p`/`part_q` group total equivalence |
| `SplitVContract.lean` (1,368 LOC) | All 12 kernels / 20 launches | Parametric Lachesis `KLaunch.Admits` + `Prog.Launch` + `maps = []`, per-`(row, split)` global `Loc` disjointness, inter-CTA shared-memory disjointness, stream-ordered scratch reuse (`hist_c/m → part_p/q`), 64-bit `global_row` & row-tile partition bijection, batch-size and tiling invariance of the split geometry and row addressing, wide `row_offset = 4096` (`> 2^31`) witness |
| `SplitVDrawVerify.lean` (2,757 LOC) | `09{s,v}_draw_or_verify_{sample,verify}.rn.ptx` | `FLAG_MASKED` bypass, NVCC `or.b64` & align-16 exactness, all 3×132 `_sum_group_totals` insns matching `fullGroupTotal`, `zp == 0` / `active` / `qx == 0` guards, narrow (`3*pos`) & wide (`3*pos+2`) Philox cutoffs, all 4 ordinary `_bisect` loops → `Sampling.TwoLevel` + zero-weight exclusion, signed `int64` heights in `[-9e18, 9e18]` + all 3 signed `_bisect` loops → `Sampling.Marginal.target_marginal` + both-branch positive target support, and the `group + 2048 * slot` token joins of both kernels into their stored registers |
| `SplitVEndToEnd.lean` (468 LOC) | Complete 10+10 Split-V stack | Master composition theorems (`splitV_all20_hygiene_admission_and_isolation`, `splitV_stages1_to_10_ordinary_end_to_end`, `splitV_stages1_to_10_verify_end_to_end`, `splitV_philox_stream_disjoint_end_to_end`, `splitV_end_to_end_nonvacuous`) |

## PTX Provenance

- `ptx/sample_all.ptx` and `ptx/verify_all.ptx` are the multi-entry Blackwell `sm_103a` PTX modules emitted by CuTe DSL for `verify=False` and `verify=True` respectively.
- `ptx/00_*.ptx` through `ptx/09*.ptx` are the 12 exact single-entry slices (entries `0..7` are byte-identical across `sample_all.ptx` and `verify_all.ptx`), audited by `ptx/MANIFEST.sha256` and `ptx/manifest.json`.
- `ptx/*.rn.ptx` add only explicit `.rn` rounding modifiers to unmarked `add.f32`/`sub.f32`/`mul.f32` instructions (0 other line diffs across all 12 kernels), matching NVIDIA PTX default round-to-nearest-even semantics; `SplitVText/DrawSampleRaw.lean` retains the unpatched `09s_draw_or_verify_sample.ptx` as a negative control (`warned.unfused = 1`, `∀ C, ¬ KernelClaim`).

## Reproduce

Requires Lean 4.37.0 (pinned by [lean-toolchain](lean-toolchain)). `lakefile.toml` links directly to `../../theory` via relative path and pins Lachesis `b8e726c`.

```sh
cd proofs/deepinfer-cute-dsl-splitv
lake exe cache get
./check.sh
```

Or replay all 21 Split-V modules directly with `leanchecker -v`:

```sh
lake env leanchecker -v \
  SplitVText.Kit SplitVText.NormChunk \
  SplitVText.RadixHistD0 SplitVText.RadixReduceD0 \
  SplitVText.RadixHistD1 SplitVText.RadixReduceD1 \
  SplitVText.RadixHistD2 SplitVText.RadixReduceD2 \
  SplitVText.RetainedChunk SplitVText.WriteTotalsSample SplitVText.DrawSample \
  SplitVText.WriteTotalsVerify SplitVText.DrawVerify SplitVText.DrawSampleRaw \
  SplitVPTX SplitVNorm SplitVRadix SplitVRetained \
  SplitVContract SplitVDrawVerify SplitVEndToEnd
```

## Explicit TCB boundaries

- Explicit rounding patch `.ptx → .rn.ptx` (pure unmarked `add.f32`/`sub.f32`/`mul.f32` → `.rn.f32`, audited against the raw `DrawSampleRaw` negative control) and Lachesis `b8e726c` instruction decoding/ALU semantics.
- Hardware `ex2.approx.f32` in the `-22.0f` exp-skip assumes `0 ≤ y ≤ 1.5 * exp(z)` (50% headroom); FP32 online-softmax/threshold rounding drift enters explicitly through `Sampling.ErrorBudget.row_bound`.
- Full multi-thread warp-shuffle interleaving across `shfl.sync`/`bar.sync` beyond per-window PTX execution and Layer-2 algebraic proofs, host stream-launch packing matching `SplitVHostContract`, Philox statistical uniformity, `ptxas`/SASS hardware execution, and Lean 4.37 + `leanchecker`.
