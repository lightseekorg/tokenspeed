import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Exact, unnormalized inverse CDF with a strict crossing rule. No target
hardware, floating-point implementation, or random-number generator is assumed. -/
namespace Refinement437.Sampling

noncomputable def draw : List ℝ → ℝ → Option ℕ
  | [], _ => none
  | w :: ws, t => if t < w then some 0 else (draw ws (t - w)).map Nat.succ

def Owns (ws : List ℝ) (t : ℝ) (i : ℕ) : Prop :=
  (ws.take i).sum ≤ t ∧ t < (ws.take (i + 1)).sum

theorem draw_iff {ws : List ℝ} (hw : ∀ x ∈ ws, 0 ≤ x)
    {t : ℝ} (ht : 0 ≤ t) (i : ℕ) : draw ws t = some i ↔ Owns ws t i := by
  induction ws generalizing i t with
  | nil => simp [draw, Owns, ht, not_lt.mpr ht]
  | cons x xs ih =>
    have hn : ∀ y ∈ xs, 0 ≤ y := fun y hy => hw y (List.mem_cons_of_mem _ hy)
    cases i with
    | zero =>
      by_cases h : t < x <;> simp [draw, Owns, h, ht, Option.map_eq_some_iff]
    | succ i =>
      simp only [Owns, List.take_succ_cons, List.sum_cons, draw]
      split
      · rename_i h
        have hs : 0 ≤ (xs.take i).sum :=
          List.sum_nonneg (fun y hy => hn y (List.mem_of_mem_take hy))
        have hbad : ¬ x + (xs.take i).sum ≤ t := by linarith
        simp [hbad]
      · rename_i h
        have h0 : 0 ≤ t - x := sub_nonneg.mpr (le_of_not_gt h)
        rw [Option.map_eq_some_iff]
        simp only [Nat.succ.injEq, exists_eq_right]
        rw [ih hn h0 i]
        unfold Owns
        constructor <;> rintro ⟨a, b⟩ <;> constructor <;> linarith

/-- A legal coin in a positive-mass row always finds exactly one interval. -/
theorem draw_total {ws : List ℝ} (hw : ∀ x ∈ ws, 0 ≤ x)
    {t : ℝ} (ht : 0 ≤ t) (hu : t < ws.sum) : ∃! i, Owns ws t i := by
  have exists_out : ∃ i, draw ws t = some i := by
    induction ws generalizing t with
    | nil => simp at hu; exact absurd hu (not_lt.mpr ht)
    | cons x xs ih =>
      by_cases h : t < x
      · exact ⟨0, by simp [draw, h]⟩
      have hn : ∀ y ∈ xs, 0 ≤ y := fun y hy => hw y (List.mem_cons_of_mem _ hy)
      rw [List.sum_cons] at hu
      obtain ⟨j, hj⟩ := ih hn (t := t - x) (by linarith) (by linarith)
      exact ⟨j + 1, by simp [draw, h, hj]⟩
  obtain ⟨i, hi⟩ := exists_out
  exact ⟨i, (draw_iff hw ht i).mp hi, fun j hj =>
    Option.some.inj (((draw_iff hw ht j).mpr hj).symm.trans hi)⟩

/-- Splitting a row anywhere and subtracting the first block mass is exact
in real arithmetic. Equality at the split belongs to the second block. -/
theorem draw_append (xs ys : List ℝ) (t : ℝ) (hw : ∀ x ∈ xs, 0 ≤ x) (ht : 0 ≤ t) :
    draw (xs ++ ys) t = if t < xs.sum then draw xs t
      else (draw ys (t - xs.sum)).map (xs.length + ·) := by
  induction xs generalizing t with
  | nil => simp [not_lt.mpr ht]
  | cons x xs ih =>
    have hn : ∀ y ∈ xs, 0 ≤ y := fun y hy => hw y (List.mem_cons_of_mem _ hy)
    simp only [List.cons_append, List.sum_cons, List.length_cons, draw]
    by_cases h : t < x
    · have h' : t < x + xs.sum := by linarith [List.sum_nonneg hn]
      simp [h, h']
    · have test : t - x < xs.sum ↔ t < x + xs.sum := by constructor <;> intro h' <;> linarith
      have rem : t - x - xs.sum = t - (x + xs.sum) := by linarith
      simp only [ite_eq_right h, ih (t - x) hn (by linarith), test, rem]
      split <;> simp [Option.map_map, Function.comp_def, Nat.succ_add]

#print axioms draw_iff
#print axioms draw_total
#print axioms draw_append
end Refinement437.Sampling
