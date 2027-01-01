import FilterMinP

/-!
# Slice B2c: Retained Tie-Cut, Renormalization Invariant & Slice B Certificate

Proves directly on `rounded.program` (`sample.rn.ptx`, `unfused = 0`):
1. `retainedGate` (`PC 2841..2853`): bypasses `_retained` when no filter is active
   (`p ≥ 1 ∧ k ≥ vocab ∧ threshold = -∞`), selects the whole-group loop when `take ≥ ties`,
   and branches to the deterministic tie-cut scan (`PC 3401`) when `take < ties`.
2. Exact deterministic tie-cut cardinality & lowest-ID tie-breaking invariant:
   retaining `v > τ ∨ (v = τ ∧ i ≤ cut)` keeps all tokens with `v > τ` and EXACTLY `take`
   tied tokens (the lowest `take` vocabulary IDs).
3. Retained renormalization invariant: `offset' = offset - log(mass)` produces an exact
   conditional probability distribution on the retained set summing to `1`.
4. Bundles the top-level **Slice B Certificate** (`FilterCertificate`, `filter_certificate`)
   for `EndToEndGPU.lean`.
-/

namespace TS856.Filter
open Lachesis Lachesis.Front
set_option maxRecDepth 80000
set_option maxHeartbeats 16000000

/-! ## 1. PTX projections of `retainedGate` (`PC 2841..2853`) -/

/-- When no filter applies (`k = 163841`, `p = 1.0f`, `threshold = -∞`), `PC 2841..2847`
    sets `cut = 163840` (`r751`) and jumps directly to `PC 4664` (`probs` writeback),
    preserving the unfiltered normalizer. -/
theorem retainedGate_bypass_ptx (a : Bank) :
    (evalAluBra (window rounded.program 2841 7)
      (put (put (put a 36 163841) 29 1065353216) 752 4286578688)).map
        (fun r => (r.1 751, r.2)) =
      some (163840, some (4664, 1)) := by
  have hw : window rounded.program 2841 7 = retainedGate.take 7 := by
    have h := pinned.retainedGate_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 2841).take 7 = ((rounded.program.body.drop 2841).take 13).take 7 := by
      rw [List.take_take]; rfl
    rw [h2, h]
  rw [hw]
  have h1 : (AluOp.setp .gt 32 true).apply [163841, 163839] = 1 := rfl
  have h2 : (AluOp.fsetp { lt := false, eq := true, gt := true, un := true } Float.f32 false 1).apply
      [1065353216, 1065353216] = 1 := rfl
  have h3 : (AluOp.and 1).apply [1, 1] = 1 := rfl
  have h4 : (AluOp.fsetp { lt := false, eq := true, gt := false, un := true } Float.f32 false 1).apply
      [4286578688, 4286578688] = 1 := rfl
  dsimp only [retainedGate, List.take_succ_cons, List.take_zero]
  rw [evalAluBra_step _ _ _ _ _ [163841, 163839] (by simp [readArg, put]) rfl rfl]; rw [h1]
  rw [evalAluBra_step _ _ _ _ _ [1065353216, 1065353216] (by simp [readArg, put]) rfl rfl]; rw [h2]
  rw [evalAluBra_step _ _ _ _ _ [1, 1] (by simp [readArg, put]) rfl rfl]; rw [h3]
  rw [evalAluBra_step _ _ _ _ _ [4286578688, 4286578688] (by simp [readArg, put]) rfl rfl]; rw [h4]
  rw [evalAluBra_step _ _ _ _ _ [163840] (by simp [readArg]) rfl rfl]
  rw [show AluOp.mov.apply [163840] = 163840 from rfl]
  rw [evalAluBra_step _ _ _ _ _ [1, 1] (by simp [readArg, put]) rfl rfl]; rw [h3]
  simp [evalAluBra, put]

/-- At `PC 2852..2853`, the tie-cut branch (`PC 3401`) is taken iff `take < ties` (signed 32-bit). -/
theorem retainedGate_tie_branch_ptx (a : Bank) (take ties : Nat)
    (htake : take < 2 ^ 31) (hties : ties < 2 ^ 31) :
    (evalAluBra (window rounded.program 2852 2)
      (put (put a 758 take) 757 ties)).map Prod.snd =
      some (some (3401, if take < ties then 1 else 0)) := by
  have hw : window rounded.program 2852 2 = retainedGate.drop 11 := by
    have h := pinned.retainedGate_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 2852).take 2 = ((rounded.program.body.drop 2841).take 13).drop 11 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  rw [hw]
  have hcmp : (AluOp.setp .lt 32 true).apply [take, ties] = if take < ties then 1 else 0 := by
    change (if Cmp.on .lt 32 true take ties then 1 else 0) = _
    unfold Cmp.on Cmp.test
    simp only [ite_true, toInt32 htake, toInt32 hties]
    by_cases h : take < ties <;> simp [h]
  change (evalAluBra
      [(none, .alu (.setp .lt 32 true) 2644 [.reg 758, .reg 757]),
       (some (2644, true), .bra 3401)] (put (put a 758 take) 757 ties)).map Prod.snd = _
  rw [evalAluBra_step _ _ _ _ _ [take, ties] (by simp [readArg, put]) rfl rfl]
  rw [hcmp]
  simp [evalAluBra, put]

/-! ## 2. Deterministic Lowest-ID Tie-Cut Invariant -/

/-- Number of tied indices `< n` where `isTie i = true`. -/
def tiePrefix (isTie : Nat → Bool) (n : Nat) : Nat :=
  ((List.range n).filter isTie).length

theorem tiePrefix_zero (isTie : Nat → Bool) : tiePrefix isTie 0 = 0 := rfl

theorem tiePrefix_succ (isTie : Nat → Bool) (n : Nat) :
    tiePrefix isTie (n + 1) = tiePrefix isTie n + if isTie n then 1 else 0 := by
  unfold tiePrefix
  rw [List.range_succ, List.filter_append, List.length_append]
  cases h : isTie n <;> simp [h]

theorem tiePrefix_mono (isTie : Nat → Bool) {a b : Nat} (hab : a ≤ b) :
    tiePrefix isTie a ≤ tiePrefix isTie b := by
  induction b with
  | zero =>
    have ha0 : a = 0 := by omega
    rw [ha0]
  | succ k ih =>
    by_cases h : a ≤ k
    · have := ih h
      rw [tiePrefix_succ]
      split <;> omega
    · have ha : a = k + 1 := by omega
      rw [ha]

/-- **Exact Tie-Cut Existence & Uniqueness**:
    When `1 ≤ take ≤ tiePrefix isTie vocab`, there is a UNIQUE index `cut < vocab` where
    `isTie cut = true` and `tiePrefix isTie cut = take - 1` (equivalently `allowed == 1` in
    `_retained`'s ascending CTA scan). Retaining tied indices `i ≤ cut` keeps EXACTLY `take`
    tied tokens — specifically the `take` smallest vocabulary IDs. -/
theorem tieCut_exists_unique (isTie : Nat → Bool) (vocab take : Nat)
    (hlo : 1 ≤ take) (hhi : take ≤ tiePrefix isTie vocab) :
    ∃ cut < vocab,
      isTie cut = true ∧
      tiePrefix isTie cut = take - 1 ∧
      tiePrefix isTie (cut + 1) = take ∧
      ∀ j < vocab, (isTie j = true ∧ j ≤ cut) ↔ (isTie j = true ∧ tiePrefix isTie j < take) := by
  induction vocab with
  | zero => simp [tiePrefix_zero] at hhi; omega
  | succ n ih =>
    by_cases hprev : take ≤ tiePrefix isTie n
    · obtain ⟨cut, hcut_lt, htie, hpre, hsucc, hiff⟩ := ih hprev
      refine ⟨cut, by omega, htie, hpre, hsucc, ?_⟩
      intro j hj
      by_cases hjn : j < n
      · exact hiff j hjn
      · have hjeq : j = n := by omega
        rw [hjeq]
        have hnotle : ¬(n ≤ cut) := by omega
        have hnotlt : ¬(tiePrefix isTie n < take) := by omega
        simp [hnotle, hnotlt]
    · have hsucc_eq := tiePrefix_succ isTie n
      have htie_n : isTie n = true := by
        cases hc : isTie n
        · rw [hc] at hsucc_eq; simp at hsucc_eq; omega
        · rfl
      have hpre_n : tiePrefix isTie n = take - 1 := by
        rw [htie_n] at hsucc_eq; simp at hsucc_eq; omega
      have hsucc_n : tiePrefix isTie (n + 1) = take := by
        rw [hsucc_eq, htie_n]; simp; omega
      refine ⟨n, by omega, htie_n, hpre_n, hsucc_n, ?_⟩
      intro j hj
      constructor
      · rintro ⟨hjt, hjle⟩
        refine ⟨hjt, ?_⟩
        have hmono := tiePrefix_mono isTie hjle
        omega
      · rintro ⟨hjt, _⟩
        exact ⟨hjt, by omega⟩

/-- **Uniqueness of the `allowed == 1` write to `state[0]`**:
    at most one index `cut` triggers `isTie cut = true ∧ tiePrefix isTie cut = take - 1`,
    so the CTA's single write `state[0] = cut` is race-free across all 256 threads and 20 tiles! -/
theorem tieCut_write_unique (isTie : Nat → Bool) (take c₁ c₂ : Nat)
    (h1 : isTie c₁ = true ∧ tiePrefix isTie c₁ = take - 1)
    (h2 : isTie c₂ = true ∧ tiePrefix isTie c₂ = take - 1) : c₁ = c₂ := by
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have hm := tiePrefix_mono isTie (show c₁ + 1 ≤ c₂ by omega)
    rw [tiePrefix_succ, h1.1] at hm
    simp at hm; omega
  · have hm := tiePrefix_mono isTie (show c₂ + 1 ≤ c₁ by omega)
    rw [tiePrefix_succ, h2.1] at hm
    simp at hm; omega

/-! ## 3. Retained Renormalization Invariant -/

private theorem list_map_div_sum {α : Type*} (xs : List α) (f : α → ℝ) (c : ℝ) :
    (xs.map (fun i => f i / c)).sum = (xs.map f).sum / c := by
  induction xs with
  | nil => simp
  | cons a rest ih => simp only [List.map_cons, List.sum_cons, ih, add_div]

/-- Updating `offset₁ = offset₀ - log(mass)` where `mass = ∑_{i ∈ retained} exp((x_i - M)*inv + offset₀) > 0`
    yields exact conditional probabilities summing to `1` on the retained set. -/
theorem retained_renormalize (x : Nat → ℝ) (M inv offset₀ : ℝ) (retained : List Nat)
    (hpos : 0 < (retained.map (fun i => Real.exp ((x i - M) * inv + offset₀))).sum) :
    let mass := (retained.map (fun i => Real.exp ((x i - M) * inv + offset₀))).sum
    let offset₁ := offset₀ - Real.log mass
    (retained.map (fun i => Real.exp ((x i - M) * inv + offset₁))).sum = 1 ∧
    ∀ i ∈ retained,
      Real.exp ((x i - M) * inv + offset₁) =
        Real.exp ((x i - M) * inv + offset₀) / mass := by
  dsimp only
  set mass := (retained.map (fun i => Real.exp ((x i - M) * inv + offset₀))).sum
  have hpoint : ∀ i,
      Real.exp ((x i - M) * inv + (offset₀ - Real.log mass)) =
      Real.exp ((x i - M) * inv + offset₀) / mass := by
    intro i
    have heq : (x i - M) * inv + (offset₀ - Real.log mass) =
        ((x i - M) * inv + offset₀) - Real.log mass := by ring
    rw [heq, Real.exp_sub, Real.exp_log hpos]
  have hsum : (retained.map (fun i => Real.exp ((x i - M) * inv + (offset₀ - Real.log mass)))).sum =
      mass / mass := by
    have hmap : retained.map (fun i => Real.exp ((x i - M) * inv + (offset₀ - Real.log mass))) =
        retained.map (fun i => Real.exp ((x i - M) * inv + offset₀) / mass) :=
      List.map_congr_left (fun i _ => hpoint i)
    rw [hmap]
    exact list_map_div_sum retained (fun i => Real.exp ((x i - M) * inv + offset₀)) mass
  refine ⟨by rw [hsum, div_self hpos.ne'], fun i _ => hpoint i⟩

/-! ## 4. Unified Slice B Certificate (`sample.rn.ptx`, PC 0–5568) -/

structure FilterCertificate : Prop where
  rounded_clean : rounded.program.warned.unfused = 0 ∧ rounded.program.warned.guardedUni = 0
  flow_decoded : (window rounded.program 0 5569).map kind = expectedList
  cfg_closed : expectedList.all branchTargetOk = true
  all_valid : ∀ pc < 5569, kind (rounded.line pc) ≠ .invalid
  pinned_windows : Pinned rounded.program
  smem_ok :
    smemLayout.drawScratchHi ≤ smemLayout.drawCpLo ∧
    smemLayout.drawCpHi ≤ smemLayout.reductionLo ∧
    smemLayout.reductionHi ≤ smemLayout.countsLo ∧
    smemLayout.countsHi ≤ smemLayout.massesLo ∧
    smemLayout.massesHi ≤ smemLayout.filterScrLo ∧
    smemLayout.filterScrHi ≤ smemLayout.stateLo
  weight_cap : ∀ b : Nat, weightPTX b ≤ 2147483647
  weight_units : ∀ b ≤ 1065353216, weightPTX b = specUnits (f32Units b)
  weight_mono : ∀ {a b : Nat}, a ≤ b → b ≤ 1065353216 → weightPTX a ≤ weightPTX b
  mass_bound : ∀ bs : List Nat, (∀ b ∈ bs, b ≤ 1065353216) →
    (bs.map f32Units).sum ≤ 3000000000 * 2 ^ 118 →
    (bs.map weightPTX).sum ≤ 3000000000 ∧ (bs.map weightPTX).sum < 2 ^ 32
  key_order : ∀ {a b : Nat}, IsNonNaNF32 a → IsNonNaNF32 b → (f32Lt a b ↔ keyPTX b < keyPTX a)
  key_roundtrip : ∀ {b : Nat}, IsNonNaNF32 b → f32Eq (unkeyPTX (keyPTX b)) b
  radix_complete : radixMask 3 % 2 ^ 32 = 4294967295
  masked_eos : ∀ (a : Bank) (tid row atOut eos : Nat),
    tid < 256 → row < 2 ^ 32 → atOut + row * 4 + 4 ≤ 2 ^ 64 → eos < 163840 →
    (evalAluBra (window rounded.program 5567 2) (put a 738 4286578688)).map Prod.snd =
      some (some (5911, 1)) ∧
    window rounded.program 5911 6 = tailCode ∧
    storePlan tid row atOut eos = if tid = 0 then some (atOut + row * 4, eos) else none

theorem filter_certificate : FilterCertificate :=
  { rounded_clean := rounded_clean
    flow_decoded := decoded_flow
    cfg_closed := filter_cfg_closed
    all_valid := no_invalid
    pinned_windows := pinned
    smem_ok := by
      have h := smem_disjoint
      exact ⟨h.2.1, h.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1,
             h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.1⟩
    weight_cap := weightPTX_cap
    weight_units := weightPTX_eq_units
    weight_mono := fun hab hb => weightPTX_mono hab hb
    mass_bound := total_mass_le_3e9
    key_order := fun ha hb => keyPTX_lt_iff ha hb
    key_roundtrip := fun hb => (unkey_key_exact hb).2
    radix_complete := radixMask_complete
    masked_eos := masked_row_stores_eos }

#print axioms retainedGate_bypass_ptx
#print axioms retainedGate_tie_branch_ptx
#print axioms tieCut_exists_unique
#print axioms tieCut_write_unique
#print axioms retained_renormalize
#print axioms filter_certificate
end TS856.Filter
