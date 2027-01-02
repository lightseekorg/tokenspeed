import Certificate
import ScanRoute
import ScanObserve
import ScanTrace
import ScanShuffle
import ScanCounterexample

namespace TS856.Scan
open Lachesis Lachesis.Front Lachesis.Exec TwoLevel FixedSelection
set_option maxHeartbeats 6000000
set_option maxRecDepth 100000

-- `sample.ptx` (raw) and `sample.rn.ptx` (rounded) have identical decoded
-- instruction bodies in Lachesis's unfused semantics (`ordinary_body`).
-- Hence every window-based scan, routing, and CFG theorem transfers directly
-- to `rounded.program`, which satisfies the `unfused = 0 ∧ guardedUni = 0`
-- frontend hygiene required by `KernelClaim`.
theorem window_rounded (i len : Nat) :
    window rounded.program i len = window raw.program i len := by
  unfold window
  rw [ordinary_body]

theorem pinned_rounded : Pinned rounded.program := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [window_rounded]; exact pinned.offset8_eq
  · rw [window_rounded]; exact pinned.offset4_eq
  · rw [window_rounded]; exact pinned.offset32_eq
  · rw [window_rounded]; exact pinned.pack_eq
  · rw [window_rounded]; exact pinned.lanes_eq
  · rw [window_rounded]; exact pinned.upA_eq
  · rw [window_rounded]; exact pinned.sendA_eq
  · rw [window_rounded]; exact pinned.predB_eq
  · rw [window_rounded]; exact pinned.exchangeA_eq
  · rw [window_rounded]; exact pinned.upB_eq
  · rw [window_rounded]; exact pinned.sumA_eq
  · rw [window_rounded]; exact pinned.lead_eq
  · rw [window_rounded]; exact pinned.outA_eq
  · rw [window_rounded]; exact pinned.checkZ_eq
  · rw [window_rounded]; exact pinned.drawWord_eq
  · rw [window_rounded]; exact pinned.slotGate_eq
  · rw [window_rounded]; exact pinned.predC_eq
  · rw [window_rounded]; exact pinned.upC_eq
  · rw [window_rounded]; exact pinned.sendC_eq
  · rw [window_rounded]; exact pinned.predD_eq
  · rw [window_rounded]; exact pinned.exchangeC_eq
  · rw [window_rounded]; exact pinned.upD_eq
  · rw [window_rounded]; exact pinned.sumC_eq
  · rw [window_rounded]; exact pinned.outC_eq

theorem flow_decoded_rounded :
    (window rounded.program 5569 349).map Flow.kind =
      (List.range 349).map (fun i => Flow.expected (5569 + i)) := by
  rw [window_rounded]
  exact Flow.decoded

theorem no_exit_rounded (xs : List Nat) (a : Bank) (z : 0 < xs.sum)
    (fit : xs.sum < 2^32) (size : xs.length = 2048) :
    (project (fun _ => 0) (window rounded.program 5652 3)
       (put a 5319 (totalWord xs))).map Prod.snd = some (some (5911, 0)) := by
  rw [window_rounded]
  exact Flow.no_exit xs a z fit size

theorem fromPack_rounded (v : Vec) :
    fromPack rounded.program v = fromPack raw.program v := by
  funext t
  simp only [fromPack, window_rounded]

theorem runWarp_rounded (inner combine : Bool) (v : Vec) :
    runWarp rounded.program inner combine v = runWarp raw.program inner combine v := by
  cases inner <;> cases combine <;> simp only [runWarp, window_rounded]

theorem finish_rounded (inner total : Bool) (w : Nat) (u v : Vec) :
    finish rounded.program inner total w u v = finish raw.program inner total w u v := by
  simp only [finish, window_rounded]

theorem scratchStage_rounded (inner : Bool) (v : Vec) :
    scratchStage rounded.program inner v = scratchStage raw.program inner v := by
  funext j
  simp only [scratchStage, firstStage, runWarp_rounded]

theorem pipeline_rounded (inner total : Bool) (v : Vec) (w : Nat) :
    pipeline rounded.program inner total v w = pipeline raw.program inner total v w := by
  simp only [pipeline, scratchStage_rounded, runWarp_rounded, finish_rounded]

theorem projectedOuter_rounded (v : Vec) (base t j : Nat) :
    projectedOuter rounded.program v base t j = projectedOuter raw.program v base t j := by
  simp only [projectedOuter, fromPack_rounded, pipeline_rounded, window_rounded]

theorem projectedInner_rounded (g : List Nat) (base t : Nat) :
    projectedInner rounded.program g base t = projectedInner raw.program g base t := by
  simp only [projectedInner, pipeline_rounded, window_rounded]

theorem projectedZero_rounded (base : Nat) :
    projectedZero rounded.program base = projectedZero raw.program base := by
  simp only [projectedZero, window_rounded]

theorem outerImage_rounded (xs : List Nat) (base : Nat) (old : Memory) :
    outerImage rounded.program xs base old = outerImage raw.program xs base old := by
  funext addr
  simp only [outerImage, projectedZero_rounded, projectedOuter_rounded]

theorem innerImage_rounded (g : List Nat) (base : Nat) (old : Memory) :
    innerImage rounded.program g base old = innerImage raw.program g base old := by
  funext addr
  simp only [innerImage, projectedInner_rounded]

theorem after_rounded (rows : Groups) (base : Nat) (old tmp : Memory) :
    after rounded.program rows base old tmp = after raw.program rows base old tmp := by
  funext i
  simp only [after, innerImage_rounded, outerImage_rounded]

theorem bounded_rounded (a : Bank) (xs : List Nat) (x : Nat) :
    bounded rounded.program a xs x = bounded raw.program a xs x := by
  simp only [bounded, fromPack_rounded, pipeline_rounded, window_rounded]

theorem choose_rounded (a : Bank) (outer : Memory) (inner : Nat → Memory) (base r : Nat) :
    choose rounded.program a outer inner base r = choose raw.program a outer inner base r := by
  simp only [choose, window_rounded]

theorem algorithm_rounded (a : Bank) (rows : Groups) (base x : Nat) (old tmp : Memory) :
    algorithm rounded.program a rows base x old tmp =
      algorithm raw.program a rows base x old tmp := by
  simp only [algorithm, bounded_rounded, choose_rounded, outerImage_rounded, after_rounded]

theorem rounded_result (a : Bank) {rows : Groups} (row : Row rows) (base x : Nat)
    (space : base + 8228 ≤ 2^32) (old tmp : Memory) :
    algorithm rounded.program a rows base x old tmp =
      token 2048 (draw (fill rows) (convert x % (rows.map List.sum).sum)) ∧
    ∃ id < 163840, algorithm rounded.program a rows base x old tmp = some id := by
  rw [algorithm_rounded]
  exact raw_result a row base x space old tmp

-- Master M0 certificate over `sample.rn.ptx` (`rounded`):
-- combines explicit-rounding frontend decode cleanliness, two-level CTA
-- parallel scan + modulo draw + bisect selection equivalence, tail store
-- window binding, and full 349-instruction scan-to-exit CFG classification.
theorem rounded_scan_certificate (a : Bank) {rows : Groups} (row : Row rows)
    (base x : Nat) (space : base + 8228 ≤ 2^32) (old tmp : Memory) :
    ∃ d, decodeKernelText rounded = .ok d ∧
      d.warned.unfused = 0 ∧ d.warned.guardedUni = 0 ∧
      algorithm d a rows base x old tmp =
        token 2048 (draw (fill rows) (convert x % (rows.map List.sum).sum)) ∧
      (∃ id < 163840, algorithm d a rows base x old tmp = some id) ∧
      window d 5911 6 = tailCode ∧
      (window d 5569 349).map Flow.kind =
        (List.range 349).map (fun i => Flow.expected (5569 + i)) := by
  obtain ⟨eq, range⟩ := rounded_result a row base x space old tmp
  exact ⟨rounded.program, rounded.decoded, explicit_marks.1, explicit_marks.2.1,
    eq, range, tail_rounded, flow_decoded_rounded⟩

-- Verify every exported theorem depends exclusively on standard Lean axioms.
#print axioms pinned_rounded
#print axioms flow_decoded_rounded
#print axioms no_exit_rounded
#print axioms rounded_result
#print axioms rounded_scan_certificate
#print axioms raw_result
#print axioms scratch_read
#print axioms outer_read
#print axioms inner_read
#print axioms zero_read
#print axioms Flow.complete
#print axioms Flow.each_store_once
#print axioms Flow.no_exit
#print axioms delivered
#print axioms shfl_step
#print axioms detected
#print axioms TS856.writer
#print axioms TS856.store_step
end TS856.Scan
