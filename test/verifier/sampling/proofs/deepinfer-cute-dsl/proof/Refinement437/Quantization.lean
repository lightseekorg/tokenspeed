import Mathlib.Analysis.SpecialFunctions.Pow.Real

/- Quantization error of the normalized fixed-point weights only. The reference
   here starts at the probability row, not the logits. This theorem neither
   assumes that the GPU implements the model nor proves anything about its RNG. -/
namespace Refinement437.Quantization
open Finset

def scale : ℝ := 2147483648
noncomputable def w (x : ℝ) : ℝ := min (↑⌊scale * x⌋₊) (scale - 1)

theorem unit_loss {x : ℝ} (hx : 0 ≤ x) (hu : x ≤ 1) :
    0 ≤ w x ∧ w x ≤ scale * x ∧ scale * x ≤ w x + 1 := by
  have hm : 1 ≤ scale := by unfold scale; norm_num
  have h := Nat.floor_le (mul_nonneg (show 0 ≤ scale by linarith) hx)
  have ht := Nat.lt_floor_add_one (scale * x)
  unfold w
  refine ⟨le_min (by positivity) (by linarith), (min_le_left _ _).trans h, ?_⟩
  rcases min_choice (↑⌊scale * x⌋₊ : ℝ) (scale - 1) with he | he
  · rw [he]; exact ht.le
  · rw [he]; nlinarith

theorem mass_error {n : ℕ} (p : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1) (s : Finset (Fin n)) :
    0 ≤ ∑ i ∈ s, w (p i) ∧
    ∑ i ∈ s, w (p i) ≤ scale * ∑ i ∈ s, p i ∧
    scale * ∑ i ∈ s, p i ≤ (∑ i ∈ s, w (p i)) + (n : ℝ) := by
  have hw := fun i => unit_loss (hp i).1 (hp i).2
  rw [Finset.mul_sum]
  refine ⟨sum_nonneg (fun i _ => (hw i).1), sum_le_sum (fun i _ => (hw i).2.1), ?_⟩
  have hi := Finset.sum_le_sum (s := s) (f := fun i => scale * p i)
    (g := fun i => w (p i) + 1) (fun i _ => (hw i).2.2)
  rw [sum_add_distrib] at hi
  have hc : s.card ≤ n := by simpa using Finset.card_le_univ s
  have hc' : (s.card : ℝ) ≤ n := by exact_mod_cast hc
  simp only [sum_const, nsmul_eq_mul, mul_one] at hi
  linarith

/-- For every event, hence in total variation, on every normalized input row. -/
theorem tv {n : ℕ} (p : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (one : ∑ i, p i = 1) (small : (n : ℝ) < scale) :
    0 < ∑ i, w (p i) ∧ ∀ s : Finset (Fin n),
      |(∑ i ∈ s, w (p i)) / (∑ i, w (p i)) - ∑ i ∈ s, p i| ≤ (n : ℝ) / scale := by
  obtain ⟨_, hi, lo⟩ := mass_error p hp univ
  rw [one, mul_one] at lo hi
  have hz : 0 < ∑ i, w (p i) := by linarith
  have hm : 0 < scale := hz.trans_le hi
  have lb (s : Finset (Fin n)) :
      (∑ i ∈ s, p i) - (n : ℝ) / scale ≤ (∑ i ∈ s, w (p i)) / (∑ i, w (p i)) := by
    obtain ⟨nonneg, _, lower⟩ := mass_error p hp s
    apply le_trans _ (div_le_div_of_nonneg_left nonneg hz hi)
    rw [sub_le_iff_le_add, ← add_div, le_div_iff₀ hm]
    linarith
  refine ⟨hz, fun s => abs_le.mpr ⟨by linarith [lb s], ?_⟩⟩
  have cs := Finset.subset_univ s
  have hp' := Finset.sum_sdiff (f := p) cs
  have hw' := Finset.sum_sdiff (f := fun i => w (p i)) cs
  have add := congrArg (fun a => a / (∑ i, w (p i))) hw'
  rw [add_div, div_self hz.ne'] at add
  linarith [lb (univ \ s)]

#print axioms tv
end Refinement437.Quantization
