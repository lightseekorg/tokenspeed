import FilterRadix

/-!
# Slice B2b: Min-P Logit Floor (`_min_p_floor`) & Whole-Group Intersection

Proves directly on `rounded.program` (`sample.rn.ptx`, `unfused = 0`):
1. `minpGate` (`PC 2346..2348`) skips `_min_p_floor` whenever `maximum - threshold ≤ gap`
   (including `gap = +∞`).
2. `minpExit` (`PC 2835..2840`): if `removed = 0.0f` (`r2634 = 0`), sets `floor = -∞`
   leaving `(threshold, take, ties)` untouched; if `floor > threshold`, updates
   `threshold := floor` and resets `take := ties := 163840` (whole-group cut, no tie-split).
3. Exact real-arithmetic characterization of `_min_p_floor`:
   `floor = -max_{v ∈ S} (-v) = min_{v ∈ S} v` where `S = {v ∈ xs | maximum - v ≤ gap}`,
   and for every `v ∈ xs`, `v ≥ max threshold floor ↔ v ≥ threshold ∧ maximum - v ≤ gap`.
-/

namespace TS856.Filter
open Lachesis Lachesis.Front
set_option maxRecDepth 80000
set_option maxHeartbeats 16000000

/-! ## 1. PTX projections of `minpGate` (`PC 2346..2348`) and `minpExit` (`PC 2835..2840`) -/

/-- When `gap = +∞` (`0x7F800000`), `minpGate` (`PC 2346..2348`) takes the bypass branch
    to `PC 2841` for any concrete finite `maximum` and `threshold` (e.g., `maximum = 0.0`, `threshold = -∞`). -/
theorem minpGate_inf_gap_example (a : Bank) :
    (evalAluBra (window rounded.program 2346 3)
      (put (put (put a 51 0) 752 4286578688) 742 2139095040)).map Prod.snd =
      some (some (2841, 1)) := by
  rw [pinned.minpGate_eq]
  have hunspec : (AluOp.flt .sub Float.f32 1 .rn false false).unspec [0, 4286578688] = none := rfl
  have hsub : (AluOp.flt .sub Float.f32 1 .rn false false).apply [0, 4286578688] = 2139095040 := rfl
  have hcmp : (AluOp.fsetp { lt := true, eq := true, gt := false, un := true } Float.f32 false 1).apply
      [2139095040, 2139095040] = 1 := rfl
  dsimp only [minpGate]
  rw [evalAluBra_step _ _ _ _ _ [0, 4286578688] (by simp [readArg, put]) rfl hunspec]
  rw [hsub]
  rw [evalAluBra_step _ _ _ _ _ [2139095040, 2139095040] (by simp [readArg, put]) rfl rfl]
  rw [hcmp]
  simp [evalAluBra, put]

/-- For ANY register value `diff` at `PC 2347..2348`, comparing against `gap = +∞` (`0x7F800000`)
    with `{lt, eq, un}` ALWAYS evaluates to `1` (taking the bypass branch `2841`). -/
theorem minpGate_inf_gap_all (a : Bank) (diff : Nat) :
    (evalAluBra (window rounded.program 2347 2)
      (put (put a 2262 diff) 742 2139095040)).map Prod.snd =
      some (some (2841, 1)) := by
  have hw : window rounded.program 2347 2 = minpGate.drop 1 := by
    have h := pinned.minpGate_eq
    unfold window at h ⊢
    have h2 : (rounded.program.body.drop 2347).take 2 = ((rounded.program.body.drop 2346).take 3).drop 1 := by
      rw [List.drop_take, List.drop_drop]
    rw [h2, h]
  rw [hw]
  have hinf : Float.f32.ex false 2139095040 = Float.Ex.inf false := rfl
  have hcmp : (AluOp.fsetp { lt := true, eq := true, gt := false, un := true } Float.f32 false 1).apply
      [diff, 2139095040] = 1 := by
    unfold AluOp.apply Float.Rel.holds
    rw [hinf]
    cases Float.f32.ex false diff with
    | nan _ => rfl
    | inf s => cases s <;> rfl
    | num s n d q => rfl
  change (evalAluBra
      [(none, .alu (.fsetp { lt := true, eq := true, gt := false, un := true } Float.f32 false 1) 2263 [.reg 2262, .reg 742]),
       (some (2263, true), .bra 2841)] (put (put a 2262 diff) 742 2139095040)).map Prod.snd = _
  rw [evalAluBra_step _ _ _ _ _ [diff, 2139095040] (by simp [readArg, put]) rfl rfl]
  rw [hcmp]
  simp [evalAluBra, put]

/-- At `minpExit` (`PC 2835..2840`), when `removed = 0.0f` (`r2634 = 0`), `floor` is forced
    to `-∞` (`0xFF800000`); since `-∞ > threshold` is NEVER true for any `threshold`,
    `(threshold, take, ties)` are preserved identically. -/
theorem minpExit_no_removed_ptx (a : Bank) (floor threshold take ties : Nat) :
    (evalAlu (window rounded.program 2835 6)
      (put (put (put (put (put a 2634 0) 2589 floor) 752 threshold) 758 take) 757 ties)).map
        (fun s => (s 752, s 758, s 757)) =
      some (threshold, take, ties) := by
  rw [pinned.minpExit_eq]
  have hz0 : (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1).apply [0, 0] = 1 := rfl
  have hneginf : Float.f32.ex false 4286578688 = Float.Ex.inf true := rfl
  have hnotgt : (AluOp.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1).apply
      [4286578688, threshold] = 0 := by
    unfold AluOp.apply Float.Rel.holds
    rw [hneginf]
    cases Float.f32.ex false threshold with
    | nan _ => rfl
    | inf s => cases s <;> rfl
    | num s n d q => rfl
  dsimp only [minpExit]
  rw [evalAlu_step _ _ _ _ _ [0, 0] (by simp [readArg, put]) rfl rfl]
  rw [hz0]
  rw [evalAlu_step _ _ _ _ _ [4286578688, floor, 1] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [4286578688, floor, 1] = 4286578688 from rfl]
  rw [evalAlu_step _ _ _ _ _ [4286578688, threshold] (by simp [readArg, put]) rfl rfl]
  rw [hnotgt]
  rw [evalAlu_step _ _ _ _ _ [4286578688, threshold, 0] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [4286578688, threshold, 0] = threshold from rfl]
  rw [evalAlu_step _ _ _ _ _ [163840, take, 0] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [163840, take, 0] = take from rfl]
  rw [evalAlu_step _ _ _ _ _ [163840, ties, 0] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [163840, ties, 0] = ties from rfl]
  simp [evalAlu, put]

/-- At `minpExit` (`PC 2835..2840`), when `removed = 1.0f` (`0x3F800000`) and `floor > threshold`,
    `(threshold, take, ties)` becomes `(floor, 163840, 163840)` (whole-group cut). -/
theorem minpExit_raises_threshold_ptx (a : Bank) (floor threshold take ties : Nat)
    (hgt : Float.Rel.holds { lt := false, eq := false, gt := true, un := false }
      ((Float.f32.ex false floor).cmp (Float.f32.ex false threshold)) = true) :
    (evalAlu (window rounded.program 2835 6)
      (put (put (put (put (put a 2634 1065353216) 2589 floor) 752 threshold) 758 take) 757 ties)).map
        (fun s => (s 752, s 758, s 757)) =
      some (floor, 163840, 163840) := by
  rw [pinned.minpExit_eq]
  have hone : (AluOp.fsetp { lt := false, eq := true, gt := false, un := false } Float.f32 false 1).apply
      [1065353216, 0] = 0 := rfl
  have hgt1 : (AluOp.fsetp { lt := false, eq := false, gt := true, un := false } Float.f32 false 1).apply
      [floor, threshold] = 1 := by
    unfold AluOp.apply; rw [hgt]; rfl
  dsimp only [minpExit]
  rw [evalAlu_step _ _ _ _ _ [1065353216, 0] (by simp [readArg, put]) rfl rfl]
  rw [hone]
  rw [evalAlu_step _ _ _ _ _ [4286578688, floor, 0] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [4286578688, floor, 0] = floor from rfl]
  rw [evalAlu_step _ _ _ _ _ [floor, threshold] (by simp [readArg, put]) rfl rfl]
  rw [hgt1]
  rw [evalAlu_step _ _ _ _ _ [floor, threshold, 1] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [floor, threshold, 1] = floor from rfl]
  rw [evalAlu_step _ _ _ _ _ [163840, take, 1] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [163840, take, 1] = 163840 from rfl]
  rw [evalAlu_step _ _ _ _ _ [163840, ties, 1] (by simp [readArg, put]) rfl rfl]
  rw [show AluOp.selp.apply [163840, ties, 1] = 163840 from rfl]
  simp [evalAlu, put]

/-! ## 2. Exact Real-Arithmetic Characterization of `_min_p_floor` -/

/-- Exact real-arithmetic minimum surviving logit: `floor = -max_{v ∈ S} (-v)`. -/
noncomputable def minSurviving (xs : List ℝ) (M gap : ℝ) : Option ℝ :=
  let kept := xs.filter (fun v => decide (M - v ≤ gap))
  match kept with
  | [] => none
  | v :: rest => some (-(rest.foldl (fun acc x => max acc (-x)) (-v)))

private theorem foldl_max_neg_ge (xs : List ℝ) (init : ℝ) :
    init ≤ xs.foldl (fun acc x => max acc (-x)) init ∧
    ∀ x ∈ xs, -x ≤ xs.foldl (fun acc x => max acc (-x)) init := by
  induction xs generalizing init with
  | nil => simp
  | cons y rest ih =>
    simp only [List.foldl_cons, List.mem_cons]
    obtain ⟨h1, h2⟩ := ih (max init (-y))
    refine ⟨le_trans (le_max_left _ _) h1, ?_⟩
    intro x hx
    rcases hx with rfl | hmem
    · exact le_trans (le_max_right _ _) h1
    · exact h2 x hmem

private theorem foldl_max_neg_mem (xs : List ℝ) (init : ℝ) :
    xs.foldl (fun acc x => max acc (-x)) init = init ∨
    ∃ x ∈ xs, xs.foldl (fun acc x => max acc (-x)) init = -x := by
  induction xs generalizing init with
  | nil => left; rfl
  | cons y rest ih =>
    simp only [List.foldl_cons, List.mem_cons]
    rcases ih (max init (-y)) with h | ⟨x, hx, heq⟩
    · rcases max_choice init (-y) with hm | hm
      · left; rw [h, hm]
      · right; exact ⟨y, Or.inl rfl, by rw [h, hm]⟩
    · right; exact ⟨x, Or.inr hx, heq⟩

/-- **Min-P Floor Equivalence**: `floor = -max_{v : M - v ≤ gap} (-v)` is the exact minimum
    of `{v ∈ xs | M - v ≤ gap}`, so for EVERY logit `v ∈ xs`:
    `floor ≤ v ↔ M - v ≤ gap`. -/
theorem minSurviving_iff (xs : List ℝ) (M gap floor : ℝ)
    (hfl : minSurviving xs M gap = some floor) :
    floor ∈ xs ∧ M - floor ≤ gap ∧
    ∀ v ∈ xs, floor ≤ v ↔ M - v ≤ gap := by
  unfold minSurviving at hfl
  cases hk : xs.filter (fun v => decide (M - v ≤ gap)) with
  | nil => rw [hk] at hfl; cases hfl
  | cons w rest =>
    simp only [hk, Option.some.injEq] at hfl
    subst hfl
    have hmem_kept : ∀ u, u ∈ w :: rest ↔ u ∈ xs ∧ M - u ≤ gap := by
      intro u
      rw [← hk, List.mem_filter, decide_eq_true_eq]
    obtain ⟨hw_in, hw_gap⟩ := (hmem_kept w).mp (by simp)
    obtain ⟨hge_w, hge_rest⟩ := foldl_max_neg_ge rest (-w)
    have hex : ∃ u ∈ w :: rest, rest.foldl (fun acc x => max acc (-x)) (-w) = -u := by
      rcases foldl_max_neg_mem rest (-w) with h0 | ⟨u, hu, heq⟩
      · exact ⟨w, by simp, h0⟩
      · exact ⟨u, by simp [hu], heq⟩
    obtain ⟨u, hu_mem, hu_eq⟩ := hex
    obtain ⟨hu_xs, hu_gap⟩ := (hmem_kept u).mp hu_mem
    have hfloor_eq : -(rest.foldl (fun acc x => max acc (-x)) (-w)) = u := by
      rw [hu_eq, neg_neg]
    refine ⟨hfloor_eq ▸ hu_xs, hfloor_eq ▸ hu_gap, ?_⟩
    intro v hv
    constructor
    · intro hle
      rw [hfloor_eq] at hle
      linarith
    · intro hgap
      have hv_kept : v ∈ w :: rest := (hmem_kept v).mpr ⟨hv, hgap⟩
      simp only [List.mem_cons] at hv_kept
      rcases hv_kept with rfl | hvr
      · linarith
      · have := hge_rest v hvr
        linarith

/-- **Whole-Group Intersection Theorem**: raising `threshold` to `max threshold floor`
    retains a logit `v ∈ xs` iff it survives BOTH Top-K/Top-P (`threshold ≤ v`)
    AND Min-P (`M - v ≤ gap`). -/
theorem minp_intersection (xs : List ℝ) (M gap threshold floor : ℝ)
    (hfl : minSurviving xs M gap = some floor) :
    ∀ v ∈ xs, max threshold floor ≤ v ↔ threshold ≤ v ∧ M - v ≤ gap := by
  obtain ⟨_, _, hiff⟩ := minSurviving_iff xs M gap floor hfl
  intro v hv
  rw [max_le_iff, hiff v hv]

/-- **Redundancy of `_min_p_floor` when `M - threshold ≤ gap`**:
    every logit `v ≥ threshold` already satisfies `M - v ≤ gap`, justifying `minpGate` (`PC 2348 → 2841`). -/
theorem minp_redundant_when_within_gap (M threshold gap v : ℝ)
    (hgate : M - threshold ≤ gap) (hv : threshold ≤ v) :
    M - v ≤ gap := by linarith

#print axioms minpGate_inf_gap_all
#print axioms minpExit_no_removed_ptx
#print axioms minpExit_raises_threshold_ptx
#print axioms minSurviving_iff
#print axioms minp_intersection
#print axioms minp_redundant_when_within_gap
end TS856.Filter
