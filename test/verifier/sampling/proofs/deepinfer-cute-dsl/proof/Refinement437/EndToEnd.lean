import Refinement437.SourceProof
import Refinement437.ErrorBudget
import Refinement437.Bridge

/- Compose per-position error bounds with selection over a finite draw
   space. Rows are already past penalties. The oracle and machine masks may
   differ. Projection of the actual prefix scans is an explicit obligation. -/
noncomputable section
namespace Refinement437.EndToEnd
open Refinement437.ErrorBudget _root_.TwoLevel Refinement437.SourceProof Finset

def occurrences (f : Nat → Option Nat) (total id : Nat) : Nat :=
  ((Finset.range total).filter fun r => f r = some id).card

theorem hit_count {gs : Groups} {g : List Nat} {i j w : Nat}
    (hg : gs[i]? = some g) (hw : g[j]? = some w) (f : Nat → Option Nat)
    (spec : ∀ r < Refinement437.Layout.total gs, f r = token gs.length (_root_.FixedSelection.draw gs r)) :
    occurrences f (Refinement437.Layout.total gs) (i + gs.length * j) = w := by
  have hi := (List.getElem?_eq_some_iff.mp hg).choose
  have same : ((Finset.range (Refinement437.Layout.total gs)).filter fun r =>
      f r = some (i + gs.length * j)) = Refinement437.Layout.hits gs i j := by
    unfold Refinement437.Layout.hits
    apply Finset.filter_congr
    intro r hr
    have valid := Finset.mem_range.mp hr
    obtain ⟨x, y, k, _, picked, hk, _, _⟩ := _root_.FixedSelection.supported valid
    have hx := (List.getElem?_eq_some_iff.mp hk).choose
    rw [spec r valid, picked]
    simp only [token, Option.map_some, Option.some.injEq]
    constructor
    · intro eq
      have a := Refinement437.Layout.slot_roundtrip y hx
      rw [eq] at a
      have b := Refinement437.Layout.slot_roundtrip j hi
      ext <;> simp only <;> omega
    · intro eq
      cases eq
      rfl
  exact (congrArg Finset.card same).trans (Refinement437.Layout.count hg hw)

variable {n : Nat}

-- Bind a logical token to its own unique cell, including zero-mass tokens.
-- Conservation prevents extra mass in padding or duplicated groups.
structure LayoutOK (a : Fin n → Atom) (gs : Groups) : Prop where
  cells : ∀ i : Fin n, ∃ g w,
    gs[i.val % gs.length]? = some g ∧ g[i.val / gs.length]? = some w ∧
    (w : ℝ) = Refinement437.Quantization.scale * machineMass (a i)
  total : (Refinement437.Layout.total gs : ℝ) = Refinement437.Quantization.scale * ∑ i, machineMass (a i)

def chance (f : Nat → Option Nat) (total : Nat) (s : Finset (Fin n)) :=
  (∑ i ∈ s, (occurrences f total i.val : ℝ)) / total

theorem law {gs : Groups} (a : Fin n → Atom) (ok : LayoutOK a gs)
    (f : Nat → Option Nat)
    (spec : ∀ r < Refinement437.Layout.total gs, f r = token gs.length (_root_.FixedSelection.draw gs r))
    (s : Finset (Fin n)) :
    chance f (Refinement437.Layout.total gs) s =
      (∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) := by
  have hc (i : Fin n) : (occurrences f (Refinement437.Layout.total gs) i.val : ℝ) =
      Refinement437.Quantization.scale * machineMass (a i) := by
    obtain ⟨g, w, hg, hw, eq⟩ := ok.cells i
    have t := hit_count hg hw f spec
    rw [Refinement437.Layout.token_roundtrip] at t
    rw [t, eq]
  unfold chance
  simp only [hc, ← Finset.mul_sum]
  rw [ok.total]
  exact mul_div_mul_left _ _ (by unfold Refinement437.Quantization.scale; norm_num)

theorem end_to_end (a : Fin n → Atom) (m β c B eb : ℝ)
    (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2)
    (gs : Groups) (levels : Nat) (layout : LayoutOK a gs)
    (depth : ∀ g ∈ gs, g.length ≤ 2 ^ levels) :
    0 < Refinement437.Layout.total gs ∧ Refinement437.Layout.total gs < 2 ^ 32 ∧ ∀ s : Finset (Fin n),
    chance (cudaSelect gs) (Refinement437.Layout.total gs) s =
      chance (npuSelect levels gs) (Refinement437.Layout.total gs) s ∧
    |chance (cudaSelect gs) (Refinement437.Layout.total gs) s -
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
  unfold Refinement437.Quantization.scale at z
  have low : (0 : ℝ) < Refinement437.Layout.total gs := by linarith [bound.1]
  have high : (Refinement437.Layout.total gs : ℝ) < 2 ^ 32 := by linarith
  refine ⟨by exact_mod_cast low, by exact_mod_cast high, fun s => ?_⟩
  rw [law a layout (cudaSelect gs)
        (fun r hr => (selector_refinement gs r levels hr depth).1) s,
      law a layout (npuSelect levels gs)
        (fun r hr => (selector_refinement gs r levels hr depth).2) s]
  exact ⟨rfl, bound.2 s⟩

#print axioms hit_count
#print axioms law
#print axioms end_to_end
end Refinement437.EndToEnd
