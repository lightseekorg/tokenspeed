/-
Copyright (c) 2026 LightSeek Foundation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
-/
import SplitVPTX
import SplitVNorm
import SplitVRadix
import SplitVRetained
import SplitVContract
import SplitVDrawVerify
import Sampling.SplitV
import Sampling.EndToEnd
import Sampling.Marginal
import Sampling.ErrorBudget
import Sampling.Quantization
import Sampling.IntegerBounds
import Sampling.TwoLevel
import Sampling.FixedSelection
import Sampling.Packing

/-!
# Split-V CuTe DSL DeepInfer — End-to-End Composition (Layer-1A PTX × Layer-2 Mathlib)

Composes the complete 12-kernel, 20-launch (`10 sample + 10 verify`) Split-V CuTe DSL
DeepInfer verification stack (`V = 163840`, `CHUNK_V = 16384`, `S = 10` splits,
`G = 2048` groups, `slots = 128`, `row_tile = 2048`, 2-way digit-0 smem privatization):

1. **PTX Hygiene, Rounding Negative Control, All-20 Lachesis Admission & Memory Isolation**
   (`splitV_all20_hygiene_admission_and_isolation`):
   Combines `SplitVPTX` (all 20 decoded `.rn.ptx` entries + raw `.ptx` negative control),
   `SplitVNorm` / `SplitVRadix` / `SplitVRetained` / `SplitVContract` (zero `nctaid.x`
   dependence across all 12 kernels, `KLaunch.Admits` + `Prog.Launch` + `maps = []`,
   stream-ordered scratch reuse, per-`(row, split)` global `Loc` disjointness, inter-CTA
   shared-memory isolation, and wide `> 2^31` `Int64` `global_row` indexing).
2. **Ordinary Sampling End-to-End Stages 1–10 → Layer-2 TV-Error Bound & Support**
   (`splitV_stages1_to_10_ordinary_end_to_end`):
   Chains chunked softmax (`SplitVNorm`), 3-pass `10+11+11` radix filtering & `-22.0f`
   unconditional-count skip (`SplitVRadix`), retained chunk skip & clamped tie-break &
   10-split `part_p` quantization (`SplitVRetained`), and `draw_sample` 10-split group sum,
   narrow Philox `seq = 3 * pos` rejection-modulo cutoff, and 2-level strict-`>` bisection
   (`SplitVDrawVerify`) into `Sampling.EndToEnd.end_to_end_two_level` TV-error bounds over
   `[0, cutoff (2^32 - 1) Z)`, positive-weight / `< 163840` support with the stored token
   join, and batch-size and row-tiling invariance of the split geometry and row addressing.
3. **Speculative Verification End-to-End Stages 1–10 → Exact `target_marginal` & Support**
   (`splitV_stages1_to_10_verify_end_to_end`):
   Chains `write_totals_chunk` verify (`part_q` post-dominance & 10-split `part_p`/`part_q`
   totals) and `draw_verify` (10-split `part_p`/`part_q` sum, `qx == 0` guard, wide Philox
   `seq = 3 * pos + 2`, overflow-free signed 64-bit heights in `[-9e18, 9e18]`, and all 3
   signed `_bisect` PTX loops) into exact `Sampling.Marginal.target_marginal` preservation,
   both-branch positive target support, and the same split geometry and row addressing
   invariance.
4. **Philox Stream Disjointness & Concrete Machine-Checked Non-Vacuity Witness**
   (`splitV_philox_stream_disjoint_end_to_end`, `splitV_end_to_end_nonvacuous`).
-/

namespace SplitV.EndToEnd

open Finset Lachesis Lachesis.Front SplitV SplitV.Contract Sampling.Packing

/-! ## 1. All-20 Hygiene, Rounding Control, Lachesis Admission & Memory Isolation -/

/-- **Unified All-20 PTX Hygiene, Rounding Negative Control, Lachesis Admission, and
Memory Isolation Theorem**:
For every valid row tile (`1 ≤ chunkRows ≤ 2048`, `chunkRows ≤ scratchRows ≤ 2048`,
`rowOffset + chunkRows ≤ totalRows ≤ 6553`, `eos < 163840`), ALL 10 `sample` launches and
ALL 10 `verify` launches simultaneously satisfy:
1. Full decoded `.rn.ptx` hygiene (`Hygienic`, `SplitVABI`, zero global/generic atomics,
   zero grid/cluster sync, zero `div.approx`/`rcp.approx`, in-bounds branches, zero atomics
   and zero approx ops in `drawSample`/`drawVerify`), plus the raw `.ptx` negative control
   (`drawSampleRaw.program.warned.unfused = 1`, `∀ C, ¬ KernelClaim drawSampleRaw C`).
2. Zero `nctaid.x` / `nctaid.y` dependence across all 12 kernels (guaranteeing row-wise
   independence of batch size and tile width).
3. Lachesis `SplitVHostContract L`, `KLaunch.Admits`, `Prog.Launch`, and `maps = []` on
   every launch in `sampleStream L` and `verifyStream L`, plus stream-ordered scratch reuse
   (`hist_c`/`hist_m` → `part_p`/`part_q`).
4. Exact 64-bit `global_row = rowOffset + localRow` indexing (`global_row * 655360 < 2^63`)
   and unique row-tile partition bijection. -/
theorem splitV_all20_hygiene_admission_and_isolation
    {totalRows scratchRows rowOffset chunkRows eos : Nat}
    (hchunk_pos : 0 < chunkRows) (hchunk_le : chunkRows ≤ rowTileLimit)
    (hchunk_scr : chunkRows ≤ scratchRows) (hscr_le : scratchRows ≤ rowTileLimit)
    (htile : rowOffset + chunkRows ≤ totalRows) (htot_le : totalRows ≤ demoMaxRows)
    (heos : eos < vocabSize) :
    let L := demoLayout totalRows scratchRows rowOffset chunkRows eos
    -- (1) Decoded PTX hygiene across all 10 sample + 10 verify entries + raw negative control
    (samplePrograms.length = 10 ∧ verifyPrograms.length = 10 ∧
      (∀ d ∈ samplePrograms,
        Hygienic d ∧ SplitVABI d ∧
        matchingPCs isGlobalOrGenericAtom d.body = [] ∧
        matchingPCs isGridOrClusterSync d.body = [] ∧
        matchingPCs isDivOrRcpApprox d.body = [] ∧
        d.body.all (branchTargetInBounds d.body.length) = true) ∧
      (∀ d ∈ verifyPrograms,
        Hygienic d ∧ SplitVABI d ∧
        matchingPCs isGlobalOrGenericAtom d.body = [] ∧
        matchingPCs isGridOrClusterSync d.body = [] ∧
        matchingPCs isDivOrRcpApprox d.body = [] ∧
        d.body.all (branchTargetInBounds d.body.length) = true) ∧
      drawSampleRaw.program.warned.unfused = 1 ∧
      (∀ C, ¬ KernelClaim drawSampleRaw C)) ∧
    -- (2) Zero `nctaid` dependence across all 12 compiled Split-V kernels
    (normChunk.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
      radixHistD0.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
      radixHistD1.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
      radixHistD2.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
      radixReduceD0.program.sregs = [.ctaid .x, .tid .x] ∧
      radixReduceD1.program.sregs = [.ctaid .x, .tid .x] ∧
      radixReduceD2.program.sregs = [.ctaid .x, .tid .x] ∧
      retainedChunk.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
      writeTotalsSample.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
      writeTotalsVerify.program.sregs = [.ctaid .x, .ctaid .y, .tid .x] ∧
      drawSample.program.sregs = [.ctaid .x, .tid .x] ∧
      drawVerify.program.sregs = [.ctaid .x, .tid .x]) ∧
    -- (3) Host contract + all-20 Lachesis admission + stream-ordered scratch reuse
    (SplitVHostContract L ∧
      (∀ entry ∈ sampleStream L,
        entry.1.Admits entry.2 ∧ (entry.1.prog entry.2).Launch ∧ entry.1.maps = []) ∧
      (∀ entry ∈ verifyStream L,
        entry.1.Admits entry.2 ∧ (entry.1.prog entry.2).Launch ∧ entry.1.maps = []) ∧
      (∀ sRadix ∈ ([1, 3, 5, 6] : List Nat), ∀ sTotals ∈ ([8, 9] : List Nat),
        sRadix < sTotals)) ∧
    -- (4) Exact 64-bit `global_row` arithmetic & row-tile partition bijection
    ((∀ localRow < rowTileLimit,
        alu (.add 64) [alu (.cvt 64 32 true) [rowOffset], alu (.cvt 64 32 false) [localRow]] =
          rowOffset + localRow ∧
        alu (.mulLo 64) [rowOffset + localRow, rowBytes] = (rowOffset + localRow) * rowBytes ∧
        (rowOffset + localRow) * rowBytes < 2 ^ 63) ∧
      (∀ g < totalRows,
        let tileIdx := g / rowTileLimit
        let rOff := tileIdx * rowTileLimit
        let lRow := g % rowTileLimit
        lRow < min rowTileLimit (totalRows - rOff) ∧
        rOff + min rowTileLimit (totalRows - rOff) ≤ totalRows ∧
        rOff + lRow = g)) := by
  intro L
  have hhyg := splitV_all_entries_hygiene
  have hnorm := SplitV.Norm.normChunk_metadata_and_no_nctaid
  have hrad := SplitV.Radix.radix_all6_metadata_and_no_nctaid
  have hret := SplitV.Retained.retained_and_writeTotals_metadata
  have hadm := splitV_demo_all20_admit hchunk_pos hchunk_le hchunk_scr hscr_le htile htot_le heos
  have hroff : rowOffset < 2 ^ 31 := by unfold demoMaxRows at htot_le; omega
  refine ⟨⟨hhyg.1, hhyg.2.1, hhyg.2.2.1, hhyg.2.2.2.1, hhyg.2.2.2.2.2.1, hhyg.2.2.2.2.2.2.1⟩,
    ⟨hnorm.2.2.1, hrad.2.2.2.2.2.2.1, hrad.2.2.2.2.2.2.2.1, hrad.2.2.2.2.2.2.2.2.1,
      hrad.2.2.2.2.2.2.2.2.2.1, hrad.2.2.2.2.2.2.2.2.2.2.1, hrad.2.2.2.2.2.2.2.2.2.2.2.1,
      hret.2.2.2.1, hret.2.2.2.2.1, hret.2.2.2.2.2.1,
      drawSample_meta.sregs_eq, drawVerify_meta.sregs_eq⟩,
    ⟨hadm.1, hadm.2.1, hadm.2.2, splitV_hist_reuse_stream_ordered⟩,
    ⟨fun localRow hlr => ?_, fun g hg => ?_⟩⟩
  · have hg := global_row_int64_exact rowOffset localRow hroff hlr
    rw [hg.1, hg.2.1]
    exact ⟨hg.2.2.1, hg.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2⟩
  · have hb := row_tile_bijection totalRows g hg
    exact ⟨hb.1, hb.2.1, hb.2.2.1⟩

/-! ## 2. Ordinary Sampling End-to-End (Stages 1–10 → TV Error, Support, Row Addressing) -/

/-- The group masses of `place 2048 128 w` are the single-CTA `fullGroupTotal`s of the
zero extension `raw w`: slots `80..127` lie past `163840` and carry no weight. -/
theorem place_group_sum_eq_fullGroupTotal {n : Nat} (hn : n ≤ vocabSize) (w : Fin n → Nat)
    {g : Nat} (hg : g < numGroups) :
    ((place numGroups numSlots w).getD g []).sum =
      Sampling.SplitV.fullGroupTotal (raw w) vocabSize numGroups 80 g := by
  have hget : (place numGroups numSlots w).getD g [] =
      List.ofFn (fun j : Fin numSlots => raw w (g + numGroups * j.val)) := by
    simp [place, List.getD_eq_getElem?_getD, hg]
  rw [hget, List.sum_ofFn, Fin.sum_univ_eq_sum_range (fun j => raw w (g + numGroups * j)),
    ← Finset.sum_range_add_sum_Ico _ (show 80 ≤ numSlots by unfold numSlots; decide)]
  have hpad : ∑ j ∈ Ico 80 numSlots, raw w (g + numGroups * j) = 0 :=
    Finset.sum_eq_zero fun j hj => by
      have hj80 := (Finset.mem_Ico.mp hj).1
      have hge : ¬ g + numGroups * j < n := by unfold vocabSize at hn; unfold numGroups; omega
      simp only [raw, hge, ↓reduceDIte]
  rw [hpad, add_zero]
  unfold Sampling.SplitV.fullGroupTotal
  refine Finset.sum_congr rfl fun j hj => ?_
  have hj80 := Finset.mem_range.mp hj
  rw [ite_eq_left (by unfold vocabSize numGroups at *; omega), Nat.mul_comm j numGroups]

/-- The zero extension `raw w` carries exactly the row mass: `∑ j < 163840, raw w j = ∑ i, w i`. -/
theorem sum_raw_eq_total {n : Nat} (hn : n ≤ vocabSize) (w : Fin n → Nat) :
    ∑ j ∈ range vocabSize, raw w j = ∑ i, w i := by
  rw [← Finset.sum_range_add_sum_Ico _ hn]
  have htail : ∑ j ∈ Ico n vocabSize, raw w j = 0 :=
    Finset.sum_eq_zero fun j hj => by
      have hnj := (Finset.mem_Ico.mp hj).1
      simp only [raw, show ¬ j < n by omega, ↓reduceDIte]
  rw [htail, add_zero, Finset.sum_range]
  exact Finset.sum_congr rfl fun i _ => by simp [raw, i.isLt]

/-- **Full Ordinary Split-V Sampling End-to-End Theorem (`sample` Stages 1–10)**:
Composes Stages 0–9 of the 10-stage Split-V CuTe DSL `sample` pipeline with Layer-2
`Sampling.SplitV` and `Sampling.EndToEnd.end_to_end_two_level`. The quantized row `w` feeds
every stage through its zero extension `raw w` over `[0, 163840)`:
1. **Stage 0 (`norm_chunk`)**: exact 10-split chunked softmax identity over `V = 163840`,
   `CHUNK_V = 16384`, `S = 10`.
2. **Stages 1–6 (3-pass `10+11+11` radix filter)**: unconditional `-22.0f` count-only skip
   across all 3 histogram kernels, and the 10 chunk sums of `raw w` add up to the draw
   modulus `Z`.
3. **Stages 7–9 (`retained_chunk`, `write_totals_chunk`, `draw_sample` totals)**: the 10-split
   quantized group totals of `raw w` equal the single-CTA `fullGroupTotal`, which is the group
   mass of the layout `gs = place 2048 128 w` that the selector bisects.
4. **Stage 9 (`draw_sample`) → Layer-2 End-to-End TV-Error Bound over Philox Rejection-Modulo
   Domain `[0, cutoff (2^32 - 1) Z)`**:
   For ANY `n ≤ 163840` and FP32 atom error budget with quantized table `gs`
   satisfying `LayoutOK a gs`, `0 < Z < 2^32` and for EVERY token event `s : Finset (Fin n)`:
   `|chance (fun x => sel (x % Z)) (cutoff (2^32 - 1) Z) s - idealProb(s)| ≤ totalBudget / idealZ`,
   where `sel r = token 2048 (execute cuda cuda gs r)` refines exact `FixedSelection.draw`.
5. **Zero-Weight & Padding-Slot Exclusion and Token Join**: every draw `r < Z` selects a cell
   `(i, j)` whose token `i + 2048 * j` is in vocabulary with strictly positive weight, and the
   `drawSample` join at `PC 512..513` writes exactly that token into the stored register `r9`.
6. **Batch-Size & Row-Tiling Invariance of the Split Geometry and Row Addressing**: the split
   count is static and every global row `g < 2^31` is addressed at `g * 655360` bytes. -/
theorem splitV_stages1_to_10_ordinary_end_to_end
    {n : Nat} (hn : n ≤ vocabSize)
    (a : Fin n → Sampling.ErrorBudget.Atom) (m β c B eb : ℝ)
    (hinv : |B - β| ≤ eb)
    (hvalid : ∀ i, Sampling.ErrorBudget.Valid m c B (a i))
    (hsmall : ∑ i, Sampling.ErrorBudget.budget m β c B eb (a i) <
      ∑ i, Sampling.ErrorBudget.idealMass m β c (a i))
    (hheadroom : (∑ i, Sampling.ErrorBudget.idealMass m β c (a i)) +
      ∑ i, Sampling.ErrorBudget.budget m β c B eb (a i) < 2)
    (w : Fin n → Nat)
    (hlayout : Sampling.EndToEnd.LayoutOK a (place numGroups numSlots w))
    (xLogits mChunk : Nat → ℝ) (M invT : ℝ) :
    let gs := place numGroups numSlots w
    let Z := Sampling.Layout.total gs
    let sel := fun r => Sampling.TwoLevel.token numGroups
      (Sampling.TwoLevel.execute Sampling.TwoLevel.cuda Sampling.TwoLevel.cuda gs r)
    -- (1) Stage 0 exact 10-split chunked softmax
    (∑ s ∈ range 10,
      Real.exp ((mChunk s - M) * invT) *
        Sampling.SplitV.chunkExpSum xLogits mChunk invT 163840 16384 s =
      ∑ i ∈ range 163840, Real.exp ((xLogits i - M) * invT)) ∧
    -- (2) Stages 1–6 radix `-22.0f` skip + 10-split chunk sums of the row equal `Z`
    (SplitV.Radix.neg22SkipsOnlyMasses radixHistD0.program.body = true ∧
      SplitV.Radix.neg22SkipsOnlyMasses radixHistD1.program.body = true ∧
      SplitV.Radix.neg22SkipsOnlyMasses radixHistD2.program.body = true ∧
      ∑ s ∈ range 10, Sampling.SplitV.chunkSum (raw w) 163840 16384 s = Z) ∧
    -- (3) Stages 7–9 10-split group totals equal the layout's group masses
    (∀ g < numGroups,
      ∑ s ∈ range 10, Sampling.SplitV.chunkGroupTotal (raw w) 163840 2048 8 s g =
        Sampling.SplitV.fullGroupTotal (raw w) 163840 2048 80 g ∧
      Sampling.SplitV.fullGroupTotal (raw w) 163840 2048 80 g = (gs.getD g []).sum) ∧
    -- (4) End-to-end TV error bound over Philox rejection-modulo domain `[0, cutoff (2^32 - 1) Z)`
    (0 < Z ∧ Z < 2 ^ 32 ∧
      ∀ s : Finset (Fin n),
        |Sampling.EndToEnd.chance (fun x => sel (x % Z))
            (Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) Z) s -
          (∑ i ∈ s, Sampling.ErrorBudget.idealMass m β c (a i)) /
            (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))| ≤
          (∑ i, Sampling.ErrorBudget.budget m β c B eb (a i)) /
            (∑ i, Sampling.ErrorBudget.idealMass m β c (a i))) ∧
    -- (5) Zero-weight & padding-slot exclusion, with the PTX token join at `PC 512..513`
    (∀ r < Z, ∃ (i j : Nat) (id : Fin n),
      Sampling.TwoLevel.execute Sampling.TwoLevel.cuda Sampling.TwoLevel.cuda gs r = some (i, j) ∧
      i < numGroups ∧ j < numSlots ∧ id.val = i + numGroups * j ∧
      sel r = some id.val ∧ id.val < vocabSize ∧ 0 < w id ∧
      ∀ (memG memP memS4 memS8 : Memory) (ra : Bank), ra 450 = i → ra 550 = j →
        ∃ rb, SplitV.DrawVerify.evalWin memG memP memS4 memS8
            (window drawSample.program 512 2) ra [] = some (rb, [], none) ∧
          rb 9 = id.val) ∧
    -- (6) Split geometry and row addressing independent of batch size and tiling
    (∀ totalRows g, g < totalRows → g < 2 ^ 31 →
      Sampling.SplitV.splitCount vocabSize chunkWidth = 10 ∧
      alu (.mulLo 64) [g, rowBytes] = g * rowBytes) := by
  intro gs Z sel
  have hnorm := SplitV.Norm.splitV_norm_chunk_refinement xLogits mChunk M invT
  have hneg := SplitV.Radix.radixHist_all3_neg22_counts_unconditional
  have hdepth : ∀ g ∈ gs, g.length ≤ 2 ^ 7 :=
    enough_rounds numGroups numSlots 7 w (by decide)
  have he2e := Sampling.EndToEnd.end_to_end_two_level a m β c B eb hinv hvalid hsmall
    hheadroom gs 7 hlayout hdepth
  have hZpos : 0 < Z := he2e.1
  have hZlt : Z < 2 ^ 32 := he2e.2.1
  have hord := SplitV.DrawVerify.splitV_ordinary_selection_and_support hn w hZpos hZlt
  have hjoin := SplitV.DrawVerify.splitV_ordinary_token_join hn w
  have hlen : gs.length = numGroups := place_length numGroups numSlots w
  have hZ : Z = ∑ i, w i :=
    conservation w (by unfold numGroups; decide) (by unfold vocabSize at hn; unfold numSlots numGroups; omega)
  refine ⟨hnorm.2.2.2,
    ⟨hneg.1, hneg.2.1, hneg.2.2.1, ?_⟩,
    fun g hg => ⟨Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal (raw w) 163840 2048 8 10 g
      (by decide), (place_group_sum_eq_fullGroupTotal hn w hg).symm⟩,
    ⟨hZpos, hZlt, fun s => ?_⟩,
    hjoin,
    fun totalRows g hg hg31 =>
      let h := splitV_batch_and_tile_invariant totalRows g hg hg31
      ⟨h.1, h.2.2.2.1⟩⟩
  · rw [Sampling.SplitV.sum_chunkSum_eq_total (raw w) (by decide) (by decide), hZ]
    exact sum_raw_eq_total hn w
  rw [hord.2.2 s]
  have htv := (he2e.2.2 s).2
  rw [hlen] at htv
  exact htv

/-! ## 3. Speculative Verification End-to-End (Stages 1–10 → `target_marginal` & Support) -/

/-- **Full Speculative Split-V Verification End-to-End Theorem (`verify` Stages 1–10)**:
Composes Stages 0–9 of the 10-stage Split-V CuTe DSL `verify` pipeline with Layer-2
`Sampling.SplitV` and `Sampling.Marginal.target_marginal`:
1. **Stage 8 (`write_totals_chunk` verify)**: `part_q` post-dominates every skip/filter branch
   (`writeTotalsVerify_part_q_always_active`), and both `part_p` and `part_q` 10-split sums
   equal exact single-CTA `fullGroupTotal` across all 2048 groups.
2. **Stage 9 (`draw_verify`)**: exact PTX match of both 10-split `part_p`/`part_q` sum loops
   (`drawVerify_sumPQ_window_eq`) and all three signed 64-bit `_bisect` loops
   (`signedBisect_windows_eq`).
3. **Exact Target Marginal Preservation (`Sampling.Marginal.target_marginal`)**:
   For ANY target and draft quantized weight tables `pW, qW : Nat → Nat` supported on
   `[0, 163840)` with `Zp ≤ 3e9` and `Zq ≤ 3e9`, the two-level `2048 × 128` signed height
   tree `twoLevelPath pW qW` satisfies `Sampling.Marginal.valid` over `[-9e18, 9e18 + 1]`
   with closed root `(0, 0)`, and for EVERY token event `A : Nat → Bool`, accepted mass plus
   height-paired rejection mass equals exact target mass `charge A (Zq * pW) tree`.
4. **Both-Branch Positive Target Support**: neither the accept branch (`s < Zq * pW x`) nor
   the paired rejection branch (`Zp * qW t < Zq * pW t`) can ever emit a zero-weight target
   token or a padding slot (`80..127`). The stored register `r14` holds exactly the emitted
   token on each path: the accept branch copies the candidate at `PC 912..914`, the paired
   rejection branch forms `group + 2048 * slot` at `PC 1373..1374`, and rows that do not verify
   form their ordinary token at `PC 534..535`.
5. **Batch-Size & Row-Tiling Invariance of the Split Geometry and Row Addressing**. -/
theorem splitV_stages1_to_10_verify_end_to_end
    (pW qW : Nat → Nat)
    (hp_zero : ∀ i ≥ vocabSize, pW i = 0) (hq_zero : ∀ i ≥ vocabSize, qW i = 0)
    (hZp_le : ∑ i ∈ Finset.range vocabSize, pW i ≤ 3000000000)
    (hZq_le : ∑ i ∈ Finset.range vocabSize, qW i ≤ 3000000000) :
    let Zp := ∑ i ∈ Finset.range vocabSize, pW i
    let Zq := ∑ i ∈ Finset.range vocabSize, qW i
    let P := fun x => Zq * pW x
    let Q := fun x => Zp * qW x
    let tree := SplitV.DrawVerify.twoLevelPath pW qW
    -- (1) `part_q` post-dominance & exact 10-split `part_p`/`part_q` group totals
    ((writeTotalsVerify.program.body.zipIdx).all
        (fun x => SplitV.Retained.verifyPostDomAt x.2 x.1) = true ∧
      (∀ g, ∑ s ∈ range 10, Sampling.SplitV.chunkGroupTotal pW 163840 2048 8 s g =
        Sampling.SplitV.fullGroupTotal pW 163840 2048 80 g) ∧
      (∀ g, ∑ s ∈ range 10, Sampling.SplitV.chunkGroupTotal qW 163840 2048 8 s g =
        Sampling.SplitV.fullGroupTotal qW 163840 2048 80 g)) ∧
    -- (2) Exact PTX match of `drawVerify` 10-split `part_p`/`part_q` loops & all 3 signed `_bisect` loops
    ((window drawVerify.program 37 6 = SplitV.DrawVerify.sumAddrCode 21 19 9 44 ∧
      window drawVerify.program 43 132 = SplitV.DrawVerify.sum10SplitsCode 44 ∧
      window drawVerify.program 545 132 = SplitV.DrawVerify.sum10SplitsCode 596) ∧
     (window drawVerify.program 1146 19 =
        SplitV.DrawVerify.signedBisectCode 1146 32816 16 1212 1214 1213 1237 ∧
      window drawVerify.program 1190 19 =
        SplitV.DrawVerify.signedBisectCode 1190 16424 16 1212 1255 1042 1270 ∧
      window drawVerify.program 1354 19 =
        SplitV.DrawVerify.signedBisectCode 1354 32816 16 1212 1432 1213 1433)) ∧
    -- (3) Valid closed signed height tree & exact `Sampling.Marginal.target_marginal`
    (Sampling.Marginal.valid P Q (-SplitV.DrawVerify.heightCap)
        (SplitV.DrawVerify.heightCap + 1) tree 0 0 ∧
      ∀ A : Nat → Bool,
        Sampling.Marginal.charge A (fun x => min (P x) (Q x)) tree +
          (∑ h ∈ Finset.Ico (-SplitV.DrawVerify.heightCap) (SplitV.DrawVerify.heightCap + 1),
            Sampling.Pairing.paid A (tree.atHeight h) (decide (0 > h)) (decide (0 > h))) =
          Sampling.Marginal.charge A P tree) ∧
    -- (4) Both-branch positive target support (accept & reject/paired) and the stored token
    ((∀ x s, x < vocabSize → s < P x → x < vocabSize ∧ 0 < pW x) ∧
     (∀ g slot, g < numGroups → slot < numSlots →
        Q (g + numGroups * slot) < P (g + numGroups * slot) →
        g + numGroups * slot < vocabSize ∧ 0 < pW (g + numGroups * slot)) ∧
     -- accept: `PC 912..914` copies the candidate into `r14` and branches to the tail store
     (∀ (memG memP memS4 memS8 : Memory) (a : Bank) x s, x < vocabSize → s < P x →
        a 872 = s → a 1015 = P x → a 792 = x →
        0 < pW x ∧
        ∃ b, SplitV.DrawVerify.evalWin memG memP memS4 memS8
            (window drawVerify.program 912 3) a [] = some (b, [], some (1375, 1)) ∧
          b 14 = x) ∧
     -- paired rejection: the join at `PC 1373..1374` forms `g + 2048 * slot` in `r14`
     (∀ (memG memP memS4 memS8 : Memory) (a : Bank) g slot, g < numGroups → slot < numSlots →
        a 1042 = g → a 1213 = slot →
        ∃ b, SplitV.DrawVerify.evalWin memG memP memS4 memS8
            (window drawVerify.program 1373 2) a [] = some (b, [], none) ∧
          b 14 = g + numGroups * slot) ∧
     -- rows that do not verify: the ordinary join at `PC 534..535` forms their token in `r14`
     (∀ (memG memP memS4 memS8 : Memory) (a : Bank) g slot, g < numGroups → slot < numSlots →
        a 463 = g → a 572 = slot →
        ∃ b, SplitV.DrawVerify.evalWin memG memP memS4 memS8
            (window drawVerify.program 534 2) a [] = some (b, [], none) ∧
          b 14 = g + numGroups * slot)) ∧
    -- (5) Split geometry and row addressing independent of batch size and tiling
    (∀ totalRows g, g < totalRows → g < 2 ^ 31 →
      Sampling.SplitV.splitCount vocabSize chunkWidth = 10 ∧
      alu (.mulLo 64) [g, rowBytes] = g * rowBytes) := by
  intro Zp Zq P Q tree
  have hmarg := SplitV.DrawVerify.splitV_verify_marginal_and_support pW qW hp_zero hq_zero hZp_le hZq_le
  exact ⟨⟨SplitV.Retained.writeTotalsVerify_part_q_always_active.1,
      fun g => Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal pW 163840 2048 8 10 g (by decide),
      fun g => Sampling.SplitV.sum_chunkGroupTotal_eq_fullGroupTotal qW 163840 2048 8 10 g (by decide)⟩,
    ⟨SplitV.DrawVerify.drawVerify_sumPQ_window_eq, SplitV.DrawVerify.signedBisect_windows_eq⟩,
    ⟨hmarg.1, hmarg.2.1⟩,
    ⟨hmarg.2.2.1, hmarg.2.2.2,
      fun memG memP memS4 memS8 a x s hx hs h872 h1015 h792 =>
        ⟨(hmarg.2.2.1 x s hx hs).2, by
          have hPx : P x < 2 ^ 64 := by
            have hpx : pW x ≤ Zp := Finset.single_le_sum (fun i _ => Nat.zero_le (pW i))
              (Finset.mem_range.mpr hx)
            have hmul : Zq * pW x ≤ 3000000000 * 3000000000 :=
              Nat.mul_le_mul hZq_le (le_trans hpx hZp_le)
            dsimp only [P]; omega
          obtain ⟨b, hb, h14⟩ := SplitV.DrawVerify.drawVerify_accept_copy_ptx memG memP memS4 memS8
            a s (P x) x (by omega) hPx h872 h1015 h792
          rw [ite_eq_left hs] at hb
          exact ⟨b, hb, h14⟩⟩,
      fun memG memP memS4 memS8 a g slot hg hslot h1042 h1213 =>
        (SplitV.DrawVerify.drawVerify_token_joins_ptx memG memP memS4 memS8 a g slot hg hslot).2
          h1042 h1213,
      fun memG memP memS4 memS8 a g slot hg hslot h463 h572 =>
        (SplitV.DrawVerify.drawVerify_token_joins_ptx memG memP memS4 memS8 a g slot hg hslot).1
          h463 h572⟩,
    fun totalRows g hg hg31 =>
      let h := splitV_batch_and_tile_invariant totalRows g hg hg31
      ⟨h.1, h.2.2.2.1⟩⟩

/-! ## 4. Philox Stream Disjointness & Concrete Machine-Checked Non-Vacuity Witness -/

/-- **Philox `(seq, counter)` Disjointness & Rejection-Modulo Cutoff Soundness**:
Across all ordinary (`drawSample`, `seq = 3 * pos`) and speculative (`drawVerify`,
`seq = 3 * pos + 2`) positions:
1. Subsequence keys `3 * pos₁` and `3 * pos₂ + 2` NEVER collide (distinct mod 3).
2. Both the 32-bit narrow cutoff (`cutoff (2^32 - 1) zp`) and 64-bit wide cutoff
   (`cutoff (2^64 - 1) qx`) are exact multiples of their moduli, making the modulo map
   uniform over `[0, zp)` and `[0, qx)`. -/
theorem splitV_philox_stream_disjoint_end_to_end (pos₁ pos₂ zp qx : Nat)
    (hzp : 0 < zp) (hzp_lt : zp ≤ 2 ^ 32 - 1)
    (hqx : 0 < qx) (hqx_lt : qx ≤ 2 ^ 64 - 1) :
    3 * pos₁ ≠ 3 * pos₂ + 2 ∧
    Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) zp % zp = 0 ∧
    0 < Sampling.IntegerBounds.cutoff (2 ^ 32 - 1) zp ∧
    Sampling.IntegerBounds.cutoff (2 ^ 64 - 1) qx % qx = 0 ∧
    0 < Sampling.IntegerBounds.cutoff (2 ^ 64 - 1) qx := by
  refine ⟨Sampling.IntegerBounds.seq_separate pos₁ pos₂, ?_, ?_, ?_, ?_⟩
  · unfold Sampling.IntegerBounds.cutoff
    exact Nat.mul_mod_left _ _
  · unfold Sampling.IntegerBounds.cutoff
    exact Nat.mul_pos (Nat.div_pos hzp_lt hzp) hzp
  · unfold Sampling.IntegerBounds.cutoff
    exact Nat.mul_mod_left _ _
  · unfold Sampling.IntegerBounds.cutoff
    exact Nat.mul_pos (Nat.div_pos hqx_lt hqx) hqx

/-- **Concrete End-to-End Machine-Checked Non-Vacuity Witness**:
Simultaneously instantiates every verified layer of the 7-module Split-V proof stack
(hygiene + raw rounding negative control, standard serving & wide `row_offset = 4096 > 2^31`
admission, `norm_chunk`, 3-pass radix + `-22.0f` skip + 2-way privatization, `retained_chunk`
+ `write_totals_chunk` tie-break, and `draw_sample`/`draw_verify` `or.b64` + align-16 +
Philox + 2-token `twoLevelPath` `Sampling.Marginal.valid`). -/
theorem splitV_end_to_end_nonvacuous :
    (samplePrograms.length = 10 ∧ verifyPrograms.length = 10 ∧
      drawSampleRaw.program.warned.unfused = 1) ∧
    (let L := demoLayout 4097 2048 4096 1 0
     2 ^ 31 < (4096 + 0) * rowBytes ∧
     SplitVHostContract L ∧
     (∀ entry ∈ sampleStream L, entry.1.Admits entry.2) ∧
     (∀ entry ∈ verifyStream L, entry.1.Admits entry.2)) ∧
    (SplitV.Radix.sortableKey 0x40000000 < SplitV.Radix.sortableKey 0x3F800000 ∧
      Nat.floor (Real.exp (-22 : ℝ) * (2 ^ 31 : ℝ)) = 0 ∧
      Sampling.SplitV.foldU32 (fun s => Sampling.SplitV.foldU32 (fun p => s + p + 1) 2) 10 = 120) ∧
    (alu (.or 64) [7 * 20480, 19 * 8] = 7 * 20480 + 19 * 8 ∧
      3 * 17 ≠ 3 * 17 + 2 ∧
      (let pW : Nat → Nat := fun i => if i = 0 then 1 else if i = 2048 then 2 else 0
       let qW : Nat → Nat := fun i => if i = 0 then 3 else 0
       Sampling.Marginal.valid (fun x => 3 * pW x) (fun x => 3 * qW x)
         (-SplitV.DrawVerify.heightCap) (SplitV.DrawVerify.heightCap + 1)
         (SplitV.DrawVerify.twoLevelPath pW qW) 0 0)) := by
  have hhyg := splitV_all_entries_hygiene
  have hwide := splitV_nonvacuous_wide_row_offset
  have hrad := SplitV.Radix.splitV_radix_nonvacuous
  have hdv := SplitV.DrawVerify.splitV_draw_verify_nonvacuous
  exact ⟨⟨hhyg.1, hhyg.2.1, hhyg.2.2.2.2.2.1⟩,
    ⟨hwide.1, hwide.2.2.2.1, hwide.2.2.2.2.1, hwide.2.2.2.2.2⟩,
    ⟨hrad.1, hrad.2.2.2.2.2.2.1, hrad.2.2.2.2.2.2.2⟩,
    ⟨hdv.1, hdv.2.2.1, hdv.2.2.2.2⟩⟩

#print axioms splitV_all20_hygiene_admission_and_isolation
#print axioms splitV_stages1_to_10_ordinary_end_to_end
#print axioms splitV_stages1_to_10_verify_end_to_end
#print axioms splitV_philox_stream_disjoint_end_to_end
#print axioms splitV_end_to_end_nonvacuous

end SplitV.EndToEnd
