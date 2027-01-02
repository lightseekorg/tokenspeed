import SplitVText.Kit
import SplitVText.NormChunk
import SplitVText.RadixHistD0
import SplitVText.RadixReduceD0
import SplitVText.RadixHistD1
import SplitVText.RadixReduceD1
import SplitVText.RadixHistD2
import SplitVText.RadixReduceD2
import SplitVText.RetainedChunk
import SplitVText.WriteTotalsSample
import SplitVText.DrawSample
import SplitVText.WriteTotalsVerify
import SplitVText.DrawVerify
import SplitVText.DrawSampleRaw

/-!
# Split-V CuTe DSL Unified PTX Fixtures & All-12 Hygiene Certificate (`SplitVPTX`)

Re-exports all 12 decoded B300 (`sm_103a`, `.reqntid 256, 1, 1`) `.rn.ptx`
kernels covering all 10 `sample` + 10 `verify` launches (`samplePrograms` and
`verifyPrograms`) plus the raw-vs-`.rn.ptx` rounding negative control
(`drawSampleRaw_rounding_control`) and unified hygiene certificate
`splitV_all_entries_hygiene`:
* `unfused = 0`, `guardedUni = 0`, `sm_103a`, `.reqntid (256, 1, 1)`,
  `peers = false`, `paired = false` on all 10+10 launches;
* `atom.global = 0` (`isGlobalOrGenericAtom = false`), `grid_sync = 0`
  (`isGridOrClusterSync = false`), `div.approx = 0` (`isDivOrRcpApprox = false`),
  and closed CFG (`branchTargetInBounds`) on all 10+10 launches;
* Zero atomics of any kind on the 9 non-histogram kernels;
* Zero atomics and zero `approx` instructions on both `drawSample` and `drawVerify`.
-/

namespace SplitV
open Lachesis Lachesis.Front

/-- All 10 `.entry` launches in `verify = False` (`sample`) stream order. -/
noncomputable def samplePrograms : List KDecoded :=
  [ normChunk.program, radixHistD0.program, radixReduceD0.program,
    radixHistD1.program, radixReduceD1.program, radixHistD2.program,
    radixReduceD2.program, retainedChunk.program, writeTotalsSample.program,
    drawSample.program ]

/-- All 10 `.entry` launches in `verify = True` (`verify`) stream order. -/
noncomputable def verifyPrograms : List KDecoded :=
  [ normChunk.program, radixHistD0.program, radixReduceD0.program,
    radixHistD1.program, radixReduceD1.program, radixHistD2.program,
    radixReduceD2.program, retainedChunk.program, writeTotalsVerify.program,
    drawVerify.program ]

/-- **Unified Split-V PTX Hygiene Certificate across all 10 `sample` + 10 `verify` launches**. -/
theorem splitV_all_entries_hygiene :
    samplePrograms.length = 10 ∧
    verifyPrograms.length = 10 ∧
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
    (matchingPCs isAnyAtom drawSample.program.body = [] ∧
     matchingPCs isAnyApprox drawSample.program.body = [] ∧
     matchingPCs isAnyAtom drawVerify.program.body = [] ∧
     matchingPCs isAnyApprox drawVerify.program.body = []) ∧
    (drawSampleRaw.program.warned.unfused = 1 ∧
     (∀ C, ¬ KernelClaim drawSampleRaw C) ∧
     drawSampleRaw.program.body = drawSample.program.body) := by
  have mkClean : ∀ d : KDecoded, d.body.all (isCleanNoAtomOp d.body.length) = true →
      d.body.all (isCleanOp d.body.length) = true := fun d h =>
    List.all_eq_true.mpr fun op hop => isCleanOp_of_noAtom (List.all_eq_true.mp h op hop)
  have mkCleanDraw : ∀ d : KDecoded, d.body.all (isCleanDrawOp d.body.length) = true →
      d.body.all (isCleanOp d.body.length) = true := fun d h =>
    List.all_eq_true.mpr fun op hop =>
      isCleanOp_of_noAtom (isCleanNoAtomOp_of_draw (List.all_eq_true.mp h op hop))
  have hS : ∀ d ∈ samplePrograms, Hygienic d ∧ SplitVABI d ∧
      d.body.all (isCleanOp d.body.length) = true := by
    intro d hd
    simp only [samplePrograms, List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨normChunk_certified.hygienic, normChunk_certified.abi, mkClean _ normChunk_clean⟩
    · exact ⟨radixHistD0_certified.hygienic, radixHistD0_certified.abi, radixHistD0_clean⟩
    · exact ⟨radixReduceD0_certified.hygienic, radixReduceD0_certified.abi, mkClean _ radixReduceD0_clean⟩
    · exact ⟨radixHistD1_certified.hygienic, radixHistD1_certified.abi, radixHistD1_clean⟩
    · exact ⟨radixReduceD1_certified.hygienic, radixReduceD1_certified.abi, mkClean _ radixReduceD1_clean⟩
    · exact ⟨radixHistD2_certified.hygienic, radixHistD2_certified.abi, radixHistD2_clean⟩
    · exact ⟨radixReduceD2_certified.hygienic, radixReduceD2_certified.abi, mkClean _ radixReduceD2_clean⟩
    · exact ⟨retainedChunk_certified.hygienic, retainedChunk_certified.abi, mkClean _ retainedChunk_clean⟩
    · exact ⟨writeTotalsSample_certified.hygienic, writeTotalsSample_certified.abi, mkClean _ writeTotalsSample_clean⟩
    · exact ⟨drawSample_certified.hygienic, drawSample_certified.abi, mkCleanDraw _ drawSample_clean⟩
  have hV : ∀ d ∈ verifyPrograms, Hygienic d ∧ SplitVABI d ∧
      d.body.all (isCleanOp d.body.length) = true := by
    intro d hd
    simp only [verifyPrograms, List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨normChunk_certified.hygienic, normChunk_certified.abi, mkClean _ normChunk_clean⟩
    · exact ⟨radixHistD0_certified.hygienic, radixHistD0_certified.abi, radixHistD0_clean⟩
    · exact ⟨radixReduceD0_certified.hygienic, radixReduceD0_certified.abi, mkClean _ radixReduceD0_clean⟩
    · exact ⟨radixHistD1_certified.hygienic, radixHistD1_certified.abi, radixHistD1_clean⟩
    · exact ⟨radixReduceD1_certified.hygienic, radixReduceD1_certified.abi, mkClean _ radixReduceD1_clean⟩
    · exact ⟨radixHistD2_certified.hygienic, radixHistD2_certified.abi, radixHistD2_clean⟩
    · exact ⟨radixReduceD2_certified.hygienic, radixReduceD2_certified.abi, mkClean _ radixReduceD2_clean⟩
    · exact ⟨retainedChunk_certified.hygienic, retainedChunk_certified.abi, mkClean _ retainedChunk_clean⟩
    · exact ⟨writeTotalsVerify_certified.hygienic, writeTotalsVerify_certified.abi, mkClean _ writeTotalsVerify_clean⟩
    · exact ⟨drawVerify_certified.hygienic, drawVerify_certified.abi, mkCleanDraw _ drawVerify_clean⟩
  have hds := draw_clean_unpack drawSample.program drawSample_clean
  have hdv := draw_clean_unpack drawVerify.program drawVerify_clean
  refine ⟨rfl, rfl, ?_, ?_, ⟨hds.1, hds.2.2.1, hdv.1, hdv.2.2.1⟩, drawSampleRaw_rounding_control⟩
  · intro d hd
    obtain ⟨hh, ha, hc⟩ := hS d hd
    obtain ⟨hg, hgr, hdiv, hbr⟩ := clean_unpack d hc
    exact ⟨hh, ha, hg, hgr, hdiv, hbr⟩
  · intro d hd
    obtain ⟨hh, ha, hc⟩ := hV d hd
    obtain ⟨hg, hgr, hdiv, hbr⟩ := clean_unpack d hc
    exact ⟨hh, ha, hg, hgr, hdiv, hbr⟩

end SplitV
