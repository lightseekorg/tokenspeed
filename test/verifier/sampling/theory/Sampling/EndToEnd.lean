module

public import Sampling.TwoLevel
public import Sampling.ErrorBudget
public import Sampling.Bridge

@[expose] public section
noncomputable section

/-! Composes per-position error bounds with discrete selection over a finite
integer draw space. Works for any backend selector whose execution refines
`Sampling.TwoLevel.token gs.length (Sampling.FixedSelection.draw gs r)`. -/
namespace Sampling.EndToEnd
open Sampling.ErrorBudget Sampling.TwoLevel Finset

def occurrences (f : Nat → Option Nat) (total id : Nat) : Nat :=
  ((Finset.range total).filter fun r => f r = some id).card

theorem hit_count {gs : Groups} {g : List Nat} {i j w : Nat}
    (hg : gs[i]? = some g) (hw : g[j]? = some w) (f : Nat → Option Nat)
    (spec : ∀ r < Sampling.Layout.total gs, f r = token gs.length (Sampling.FixedSelection.draw gs r)) :
    occurrences f (Sampling.Layout.total gs) (i + gs.length * j) = w := by
  have hi := (List.getElem?_eq_some_iff.mp hg).choose
  have same : ((Finset.range (Sampling.Layout.total gs)).filter fun r =>
      f r = some (i + gs.length * j)) = Sampling.Layout.hits gs i j := by
    unfold Sampling.Layout.hits
    apply Finset.filter_congr
    intro r hr
    have valid := Finset.mem_range.mp hr
    obtain ⟨x, y, k, _, picked, hk, _, _⟩ := Sampling.FixedSelection.supported valid
    have hx := (List.getElem?_eq_some_iff.mp hk).choose
    rw [spec r valid, picked]
    simp only [token, Option.map_some, Option.some.injEq]
    constructor
    · intro eq
      have a := Sampling.Layout.slot_roundtrip y hx
      rw [eq] at a
      have b := Sampling.Layout.slot_roundtrip j hi
      ext <;> simp only <;> omega
    · intro eq
      cases eq
      rfl
  exact (congrArg Finset.card same).trans (Sampling.Layout.count hg hw)

variable {n : Nat}

/-- Binds every logical token to a unique cell in `gs` with exact weight
conservation across all groups and slots. -/
structure LayoutOK (a : Fin n → Atom) (gs : Groups) : Prop where
  cells : ∀ i : Fin n, ∃ g w,
    gs[i.val % gs.length]? = some g ∧ g[i.val / gs.length]? = some w ∧
    (w : ℝ) = Sampling.Quantization.scale * machineMass (a i)
  total : (Sampling.Layout.total gs : ℝ) = Sampling.Quantization.scale * ∑ i, machineMass (a i)

def chance (f : Nat → Option Nat) (total : Nat) (s : Finset (Fin n)) :=
  (∑ i ∈ s, (occurrences f total i.val : ℝ)) / total

theorem law {gs : Groups} (a : Fin n → Atom) (ok : LayoutOK a gs)
    (f : Nat → Option Nat)
    (spec : ∀ r < Sampling.Layout.total gs, f r = token gs.length (Sampling.FixedSelection.draw gs r))
    (s : Finset (Fin n)) :
    chance f (Sampling.Layout.total gs) s =
      (∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) := by
  have hc (i : Fin n) : (occurrences f (Sampling.Layout.total gs) i.val : ℝ) =
      Sampling.Quantization.scale * machineMass (a i) := by
    obtain ⟨g, w, hg, hw, eq⟩ := ok.cells i
    have t := hit_count hg hw f spec
    rw [Sampling.Layout.token_roundtrip] at t
    rw [t, eq]
  unfold chance
  simp only [hc, ← Finset.mul_sum]
  rw [ok.total]
  exact mul_div_mul_left _ _ (by unfold Sampling.Quantization.scale; norm_num)

/-- Generic end-to-end TV bound for any discrete selector `f` refining
`token gs.length (FixedSelection.draw gs r)` on `[0, total gs)`. -/
theorem end_to_end (a : Fin n → Atom) (m β c B eb : ℝ)
    (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2)
    (gs : Groups) (layout : LayoutOK a gs)
    (f : Nat → Option Nat)
    (spec : ∀ r < Sampling.Layout.total gs, f r = token gs.length (Sampling.FixedSelection.draw gs r)) :
    0 < Sampling.Layout.total gs ∧ Sampling.Layout.total gs < 2 ^ 32 ∧ ∀ s : Finset (Fin n),
    |chance f (Sampling.Layout.total gs) s -
      (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
      (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i)) := by
  have bound := row_bound a m β c B eb inv valid small
  have he (i : Fin n) :
      |machineMass (a i) - idealMass m β c (a i)| ≤ budget m β c B eb (a i) := by
    apply gate_error
    intro ha hb
    have h := valid i
    exact local_error _ _ _ _ _ _ _ _ _ _ _ (h.sub ha hb) inv (h.fma ha hb) (h.op ha hb) h.prob
  have top := (abs_le.mp (on_set _ _ _ he univ)).2
  have z := layout.total
  unfold Sampling.Quantization.scale at z
  have low : (0 : ℝ) < Sampling.Layout.total gs := by linarith [bound.1]
  have high : (Sampling.Layout.total gs : ℝ) < 2 ^ 32 := by linarith
  refine ⟨by exact_mod_cast low, by exact_mod_cast high, fun s => ?_⟩
  rw [law a layout f spec s]
  exact bound.2 s

/-- Two-level specialization: both exclusive-prefix bisection (`cuda`) and
parallel-min + bounded-round search (`ascendGroup` / `ascendSlot`) agree
exactly on every event and satisfy the end-to-end TV error bound. -/
theorem end_to_end_two_level (a : Fin n → Atom) (m β c B eb : ℝ)
    (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2)
    (gs : Groups) (levels : Nat) (layout : LayoutOK a gs)
    (depth : ∀ g ∈ gs, g.length ≤ 2 ^ levels) :
    let f₁ := fun r => token gs.length (execute cuda cuda gs r)
    let f₂ := fun r => token gs.length (execute ascendGroup (ascendSlot levels) gs r)
    0 < Sampling.Layout.total gs ∧ Sampling.Layout.total gs < 2 ^ 32 ∧ ∀ s : Finset (Fin n),
    chance f₁ (Sampling.Layout.total gs) s = chance f₂ (Sampling.Layout.total gs) s ∧
    |chance f₁ (Sampling.Layout.total gs) s -
      (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
      (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i)) := by
  dsimp only
  have hspec₁ : ∀ r < Sampling.Layout.total gs,
      token gs.length (execute cuda cuda gs r) = token gs.length (Sampling.FixedSelection.draw gs r) :=
    fun r hr => congrArg (token gs.length) (both_refine gs r levels hr depth).1
  have hspec₂ : ∀ r < Sampling.Layout.total gs,
      token gs.length (execute ascendGroup (ascendSlot levels) gs r) =
        token gs.length (Sampling.FixedSelection.draw gs r) :=
    fun r hr => congrArg (token gs.length) (both_refine gs r levels hr depth).2
  obtain ⟨low, high, htv⟩ := end_to_end a m β c B eb inv valid small headroom gs layout _ hspec₁
  refine ⟨low, high, fun s => ?_⟩
  rw [law a layout _ hspec₁ s, law a layout _ hspec₂ s]
  exact ⟨rfl, by rw [← law a layout _ hspec₁ s]; exact htv s⟩

#print axioms hit_count
#print axioms law
#print axioms end_to_end
#print axioms end_to_end_two_level
end Sampling.EndToEnd
end
end
