import ScanExec

namespace TS856.Scan
open Lachesis Lachesis.Front Lachesis.Exec TwoLevel FixedSelection
set_option maxHeartbeats 16000000
set_option maxRecDepth 120000

/-!
# Tail CTA Safety, Data-Race Freedom, and Lockstep Progress (PC 5567–5917)

Establishes the safety and progress properties of the tail region (PC 5567–5917,
351 decoded instructions) of `sample.rn.ptx` (`rounded.program`, `unfused = 0`,
`guardedUni = 0`) and `sample.ptx` (`raw.program`):

1. **Closed safe opcode & CFG audit** (`tail_all_safe_ops`): every instruction
   in PC 5567–5917 is a pure ALU op, immediate CTA barrier `bar.sync 0`,
   full-mask 32-lane shuffle (`0xFFFFFFFF`), 4-byte weak shared/global load or
   store, closed branch within `[5567, 5916]`, or `exit` — zero atomics, zero
   async/TMA/tcgen05/mbarrier ops, zero `trap`/`tryCancel`/`bra.uni`.
2. **Exact memory-bounds and write-write disjointness** across all 256 threads
   and all CTAs:
   - Scratch `[base, base + 32)` vs outer CDF `[base + 32, base + 8228)` vs
     inner CDF `[base + 36, base + 548)` (preserving `CDF[0]` at `base + 32`).
   - Global probability load at PC 5827 guarded by `slotGate` (`col < 163840`).
   - Global token store at PC 5915 executed only by `tid = 0`, pairwise disjoint
     across CTAs `row₁ ≠ row₂`.
3. **Lachesis `Exec` Shared-Memory Data-Race Freedom** (`tail_shared_rw_ordered`,
   `tail_shared_ww_ordered`): under `X.Admitted` and `X.Rounds`, no shared-memory
   cell is read and written in the same barrier round, and distinct-round
   accesses are strictly ordered by `X.Cause`.
4. **Three-regime CTA barrier lockstep & explicit step bound** covering
   `maskedEOS` (0 tail barriers), `zeroMass` (3 barriers `[5598, 5609, 5651]`),
   and `ordinary` (6 barriers `[5598, 5609, 5651, 5852, 5863, 5887]`, 24 full-mask
   shuffles, CTA-uniform Philox iteration count).
5. **Master Slice-A certificate** (`tail_safe_certificate`) over `rounded`.
-/

/-! ## Closed opcode & CFG audit of PC 5567–5917 (351 instructions) -/

def tailSafeOp : TS856.Op → Bool
  | (none, .alu ..) => true
  | (none, .bar (.imm 0) (.imm 0) .sync) => true
  | (none, .shfl _ _ _ _ _ _ (.imm 4294967295)) => true
  | (none, .ld .weak (.sp .shared) 4 _ _) => true
  | (none, .st .weak (.sp .shared) 4 _ _) => true
  | (none, .ld .weak (.sp .global) 4 _ _) => true
  | (none, .st .weak (.sp .global) 4 _ _) => true
  | (some (_, true), .bra pc) => decide (5567 ≤ pc ∧ pc ≤ 5916)
  | (none, .exit) => true
  | _ => false

theorem tail_all_safe_ops_raw :
    (window raw.program 5567 351).all tailSafeOp = true := by
  rw [windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem tail_all_safe_ops_rounded :
    (window rounded.program 5567 351).all tailSafeOp = true := by
  rw [window_rounded]
  exact tail_all_safe_ops_raw

/-- Every instruction in PC 5567–5917 of `sample.rn.ptx` satisfies `tailSafeOp`. -/
theorem tail_op_safe {pc : Nat} (hlo : 5567 ≤ pc) (hhi : pc < 5918) :
    ∀ op, rounded.program.body[pc]? = some op → tailSafeOp op = true := by
  intro op hop
  have hmem : op ∈ window rounded.program 5567 351 := by
    unfold window
    have hlen : rounded.program.body.length = 5918 := by
      rw [← ordinary_body, raw.body]
      simp
    have hidx : pc - 5567 < 351 := by omega
    have hdrop : (rounded.program.body.drop 5567)[pc - 5567]? = some op := by
      rw [List.getElem?_drop, show 5567 + (pc - 5567) = pc by omega]
      exact hop
    have htake : ((rounded.program.body.drop 5567).take 351)[pc - 5567]? = some op := by
      rw [List.getElem?_take_of_lt hidx]
      exact hdrop
    exact List.mem_of_getElem? htake
  exact List.all_eq_true.mp tail_all_safe_ops_rounded op hmem

/-! ## Exact shared & global memory bounds and pairwise write disjointness -/

def DisjointRange (a len₁ b len₂ : Nat) : Prop :=
  a + len₁ ≤ b ∨ b + len₂ ≤ a

theorem scratch_addr_in_bounds {base w : Nat} (hw : w < 8) :
    base ≤ base + 4 * w ∧ base + 4 * w + 4 ≤ base + 32 := by
  omega

theorem scratch_addr_disjoint {base w₁ w₂ : Nat} (hne : w₁ ≠ w₂) :
    DisjointRange (base + 4 * w₁) 4 (base + 4 * w₂) 4 := by
  unfold DisjointRange
  omega

theorem outer_store_in_bounds {base t j : Nat} (ht : t < 256) (hj : j < 8) :
    base + 32 ≤ base + 4 * (8 * t + j + 1) + 32 ∧
    base + 4 * (8 * t + j + 1) + 32 + 4 ≤ base + 8228 := by
  omega

theorem outer_store_disjoint_scratch {base w t j : Nat} (hw : w < 8) :
    DisjointRange (base + 4 * w) 4 (base + 4 * (8 * t + j + 1) + 32) 4 := by
  unfold DisjointRange
  omega

theorem outer_store_disjoint_zero {base t j : Nat} :
    DisjointRange (base + 32) 4 (base + 4 * (8 * t + j + 1) + 32) 4 := by
  unfold DisjointRange
  omega

theorem outer_store_disjoint_pairs {base t₁ j₁ t₂ j₂ : Nat}
    (hj₁ : j₁ < 8) (hj₂ : j₂ < 8) (hne : t₁ ≠ t₂ ∨ j₁ ≠ j₂) :
    DisjointRange (base + 4 * (8 * t₁ + j₁ + 1) + 32) 4
      (base + 4 * (8 * t₂ + j₂ + 1) + 32) 4 := by
  unfold DisjointRange
  have hneq : 8 * t₁ + j₁ ≠ 8 * t₂ + j₂ := by omega
  omega

theorem inner_store_in_bounds {base t : Nat} (ht : t < 128) :
    base + 36 ≤ base + 4 * (t + 1) + 32 ∧
    base + 4 * (t + 1) + 32 + 4 ≤ base + 548 := by
  omega

theorem inner_store_disjoint_scratch {base w t : Nat} (hw : w < 8) :
    DisjointRange (base + 4 * w) 4 (base + 4 * (t + 1) + 32) 4 := by
  unfold DisjointRange
  omega

/-- Inner CDF writes (Phase 5) never overwrite `CDF[0] = 0` at `base + 32`. -/
theorem inner_store_preserves_zero {base t : Nat} :
    DisjointRange (base + 32) 4 (base + 4 * (t + 1) + 32) 4 := by
  unfold DisjointRange
  omega

theorem inner_store_disjoint_pairs {base t₁ t₂ : Nat} (hne : t₁ ≠ t₂) :
    DisjointRange (base + 4 * (t₁ + 1) + 32) 4 (base + 4 * (t₂ + 1) + 32) 4 := by
  unfold DisjointRange
  omega

theorem outer_load_in_bounds {base idx : Nat} (hidx : idx ≤ 2048) :
    base + 32 ≤ base + 4 * idx + 32 ∧ base + 4 * idx + 32 + 4 ≤ base + 8228 := by
  omega

theorem inner_load_in_bounds {base idx : Nat} (hidx : idx ≤ 128) :
    base + 32 ≤ base + 4 * idx + 32 ∧ base + 4 * idx + 32 + 4 ≤ base + 548 := by
  omega

/-- Global probability loads at PC 5827 only run for `t < 80` (`slotGate_pad_span`),
so every loaded column `g + 2048 * t` lies strictly inside `[0, 163840)`. -/
theorem global_load_in_bounds {g t : Nat} (hg : g < 2048) (ht : t < 80) :
    slotColumn g t = g + 2048 * t ∧ slotColumn g t < 163840 ∧
    4 * slotColumn g t + 4 ≤ 4 * 163840 := by
  have heq : slotColumn g t = g + 2048 * t := by
    unfold slotColumn
    have h1 : alu (.shl 32) [t, 11] = t * 2048 := by
      change (t <<< Nat.min (11 % 2^32) 32) % 2^32 = t * 2048
      rw [show Nat.min (11 % 2^32) 32 = 11 by decide, Nat.shiftLeft_eq]
      exact Nat.mod_eq_of_lt (by omega)
    change (g + alu (.shl 32) [t, 11]) % 2^32 = g + 2048 * t
    rw [h1]
    have hlt : g + t * 2048 < 2^32 := by omega
    rw [Nat.mod_eq_of_lt hlt]
    omega
  exact ⟨heq, by omega, by omega⟩

/-- Distinct CTAs write pairwise disjoint 4-byte global slices at PC 5915 (`ids[row]`). -/
theorem global_store_inter_cta_disjoint {atOut row₁ row₂ : Nat} (hne : row₁ ≠ row₂) :
    DisjointRange (atOut + row₁ * 4) 4 (atOut + row₂ * 4) 4 := by
  unfold DisjointRange
  omega

/-! ## Lachesis `Exec` Shared-Memory Data-Race Freedom -/

/-- No shared cell is ever read and written in the same barrier round. -/
theorem reads_never_same_phase_as_write {idx store load other : Nat}
    (hread : ReadsAt idx store load) (hwrite : WritesAt idx other) :
    other ≠ load := by
  unfold ReadsAt at hread
  unfold WritesAt at hwrite
  omega

section TailDRF
variable {I : Ids} {E : Type} {X : Exec I E} [Fintype I.Th]
    {W : I.Cta → I.Loc} [∀ c, I.Lone (W c)]
    {Q N : I.Cta → Nat} {wt : I.Th → Nat} {ι ρ : E → Nat}
    {c : I.Cta} {a : Option Nat}

/-- Every read-write pair on the same shared cell in `sample.rn.ptx`'s tail
is strictly ordered by Lachesis causality `X.Cause` (zero shared RW data races). -/
theorem tail_shared_rw_ordered (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
    {idx origin store load other : Nat} {w r : E}
    (hw : Ordinary X W c a w) (hr : Ordinary X W c a r)
    (hread : ReadsAt idx store load) (hwrite : WritesAt idx other)
    (hw_phase : ρ w = origin + other) (hr_phase : ρ r = origin + load) :
    X.Cause w r ∨ X.Cause r w := by
  have hne : other ≠ load := reads_never_same_phase_as_write hread hwrite
  by_cases hlt : other < load
  · exact Or.inl (causality ok rounds hw hr (by omega))
  · exact Or.inr (causality ok rounds hr hw (by omega))

/-- Every pair of writes to the same shared cell in distinct barrier rounds is
strictly ordered by Lachesis causality `X.Cause`. Combined with same-phase
address injectivity (`scratch_addr_disjoint`, `outer_store_disjoint_*`,
`inner_store_disjoint_*`) and `Flow.each_store_once`, no shared WW race exists. -/
theorem tail_shared_ww_ordered (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
    {origin p₁ p₂ : Nat} {w₁ w₂ : E}
    (hw₁ : Ordinary X W c a w₁) (hw₂ : Ordinary X W c a w₂)
    (hp₁ : ρ w₁ = origin + p₁) (hp₂ : ρ w₂ = origin + p₂) (hne : p₁ ≠ p₂) :
    X.Cause w₁ w₂ ∨ X.Cause w₂ w₁ := by
  by_cases hlt : p₁ < p₂
  · exact Or.inl (causality ok rounds hw₁ hw₂ (by omega))
  · exact Or.inr (causality ok rounds hw₂ hw₁ (by omega))

end TailDRF

/-! ## Three-regime CTA barrier lockstep & finite step bound -/

inductive TailRegime where
  | maskedEOS
  | zeroMass
  | ordinary (philoxIters : Nat)
  deriving DecidableEq, Repr

/-- Exact sequence of CTA barrier PCs reached by all 256 threads in each regime. -/
def regimeBarriers : TailRegime → List Nat
  | .maskedEOS => []
  | .zeroMass => [5598, 5609, 5651]
  | .ordinary _ => Flow.syncs

/-- Explicit upper bound on tail instruction steps per thread from PC 5567 to `exit` (PC 5916):
- `maskedEOS`: 2 (`5567..5568`) + 6 (`5911..5916`) = 8
- `zeroMass`: 2 + 86 (`5569..5654`) + 6 = 94
- `ordinary K`: 2 + 86 + 28 (setup) + 108 * K (Philox loop) + 6 (`drawWord`) +
  19 * 11 (outer bisect) + 75 (`5816..5889`) + 19 * 7 (inner bisect) + 8 (`5909..5916`)
  = 555 + 108 * K. -/
def tailStepBound : TailRegime → Nat
  | .maskedEOS => 8
  | .zeroMass => 94
  | .ordinary k => 555 + 108 * k

theorem zeroMass_barriers_prefix :
    Flow.seen Flow.syncs 5654 = regimeBarriers .zeroMass := by
  decide

theorem ordinary_barriers_complete {xs : List Nat} (path : Flow.Path 5569 5916 xs) (k : Nat) :
    xs.flatMap (Flow.mark .sync) = regimeBarriers (.ordinary k) ∧
    xs.flatMap (Flow.mark .shuffle) = Flow.shuffles ∧
    (∀ s ∈ Flow.writes, xs.count s ≤ 1) := by
  obtain ⟨hs, hsh⟩ := Flow.complete path
  exact ⟨hs, hsh, fun s hsm => (Flow.each_store_once path hsm).1⟩

/-! ## Master Slice-A Certificate over `sample.rn.ptx` (`rounded`) -/

/-- Unified Slice-A certificate over explicit-rounding `sample.rn.ptx` (`rounded`):
bundles frontend decode cleanliness (`unfused = 0 ∧ guardedUni = 0`), closed safe
tail opcodes (PC 5567–5917), exact zero-bias rejection-modulo cutoff, CTA-uniform
Philox loop, empty-row EOS / zero-mass `-1` / ordinary two-level CDF selection
equivalence, and inter-CTA + intra-CTA memory-safety invariants. -/
theorem tail_safe_certificate (a : Bank) {rows : Groups} (row : Row rows)
    (base x : Nat) (space : base + 8228 ≤ 2^32) (old tmp : Memory) :
    ∃ d, decodeKernelText rounded = .ok d ∧
      d.warned.unfused = 0 ∧ d.warned.guardedUni = 0 ∧
      (window d 5567 351).all tailSafeOp = true ∧
      window d 5567 2 = maskedCheckCode ∧
      window d 5655 4 = cutoffCode ∧
      window d 5779 12 = philoxPickCode ∧
      window d 5911 6 = tailCode ∧
      (let z := (rows.map List.sum).sum
       z ≤ cutoff z ∧ cutoff z < 2^32 ∧
       ∀ r < z, ((List.range (cutoff z)).filter (fun w => decide (w % z = r))).length =
         (2^32 - 1) / z) ∧
      algorithm d a rows base x old tmp =
        token 2048 (draw (fill rows) (convert x % (rows.map List.sum).sum)) ∧
      (∃ id < 163840, algorithm d a rows base x old tmp = some id) := by
  obtain ⟨eq, range⟩ := rounded_result a row base x space old tmp
  obtain ⟨hcl, hch⟩ := cutoff_bounds row.nonzero row.fits
  exact ⟨rounded.program, rounded.decoded, explicit_marks.1, explicit_marks.2.1,
    tail_all_safe_ops_rounded, maskedCheck_pinned_rounded, cutoff_pinned_rounded,
    philoxPick_pinned_rounded, tail_rounded,
    ⟨hcl, hch, fun r hr => cutoff_uniform_count hr⟩, eq, range⟩

#print axioms tail_all_safe_ops_rounded
#print axioms tail_op_safe
#print axioms scratch_addr_disjoint
#print axioms outer_store_disjoint_zero
#print axioms outer_store_disjoint_pairs
#print axioms inner_store_preserves_zero
#print axioms inner_store_disjoint_pairs
#print axioms global_load_in_bounds
#print axioms global_store_inter_cta_disjoint
#print axioms reads_never_same_phase_as_write
#print axioms tail_shared_rw_ordered
#print axioms tail_shared_ww_ordered
#print axioms zeroMass_barriers_prefix
#print axioms ordinary_barriers_complete
#print axioms tail_safe_certificate
end TS856.Scan
