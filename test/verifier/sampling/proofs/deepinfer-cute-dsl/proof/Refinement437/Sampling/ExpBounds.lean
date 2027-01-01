import Refinement437.ExpInterval
import Refinement437.Sampling.CDF
import Mathlib.Tactic.FieldSimp

/-! Real enclosure for the *same integer code* used by the logit checker. -/
namespace Refinement437.ExpInterval
open Real

private theorem down (a b : ℕ) (hb : 0 < b) :
    ((a / b : ℕ) : ℝ) ≤ (a : ℝ) / b := by
  apply (le_div_iff₀ (by exact_mod_cast hb : (0 : ℝ) < b)).mpr
  exact_mod_cast Nat.div_mul_le_self a b

private theorem up (a b : ℕ) (hb : 0 < b) :
    (a : ℝ) / b ≤ (ceilDiv a b : ℝ) := by
  apply (div_le_iff₀ (by exact_mod_cast hb : (0 : ℝ) < b)).mpr
  have h := Nat.lt_div_mul_add (a := a + b - 1) hb
  unfold ceilDiv
  exact_mod_cast (show a ≤ (a + b - 1) / b * b by omega)

def Contains (s : ℕ) (ab : ℕ × ℕ) (x : ℝ) : Prop :=
  (ab.1 : ℝ) / s ≤ x ∧ x ≤ (ab.2 : ℝ) / s

theorem initial_bounds {s n d : ℕ} (hs : 0 < s) (hd : 0 < d) (h : n ≤ d) :
    Contains s (initial s n d) (exp (-(n : ℝ) / d)) := by
  have ds : (0 : ℝ) < s := by exact_mod_cast hs
  have dd : (0 : ℝ) < d := by exact_mod_cast hd
  have dn : (0 : ℝ) < d + n := by positivity
  unfold Contains initial
  dsimp only
  constructor
  · apply (div_le_div_of_nonneg_right (down _ _ hd) ds.le).trans
    rw [Nat.cast_mul, Nat.cast_sub h]
    apply le_trans _ (Real.add_one_le_exp _)
    apply le_of_eq
    field_simp
    ring
  · apply le_trans _ (div_le_div_of_nonneg_right (up _ _ (Nat.add_pos_left hd n)) ds.le)
    rw [Nat.cast_mul, Nat.cast_add, neg_div, Real.exp_neg]
    have hi := (inv_le_inv₀ (exp_pos ((n : ℝ) / d)) (by positivity : 0 < (n : ℝ) / d + 1)).mpr
      (Real.add_one_le_exp _)
    apply hi.trans
    apply le_of_eq
    field_simp
    ring

theorem square_bounds {s : ℕ} (hs : 0 < s) {ab : ℕ × ℕ} {x : ℝ}
    (h : Contains s ab x) : Contains s (square s ab) (x ^ 2) := by
  have ds : (0 : ℝ) < s := by exact_mod_cast hs
  have hl : (0 : ℝ) ≤ (ab.1 : ℝ) / s := by positivity
  unfold Contains square
  dsimp only
  constructor
  · apply (div_le_div_of_nonneg_right (down _ _ hs) ds.le).trans
    rw [Nat.cast_pow]
    apply le_trans _ (pow_le_pow_left₀ hl h.1 2)
    apply le_of_eq
    field_simp
  · apply le_trans _ (div_le_div_of_nonneg_right (up _ _ hs) ds.le)
    rw [Nat.cast_pow]
    apply (pow_le_pow_left₀ (hl.trans h.1) h.2 2).trans
    apply le_of_eq
    field_simp

theorem refine_bounds {s n d : ℕ} (hs : 0 < s) (hd : 0 < d) (h : n ≤ d) (i : ℕ) :
    Contains s (refine s n d i) (exp ((2 : ℝ) ^ i * (-(n : ℝ) / d))) := by
  induction i with
  | zero => simpa [refine] using initial_bounds hs hd h
  | succ i ih =>
    rw [refine, pow_succ, show (2 : ℝ) ^ i * 2 * (-(n : ℝ) / d) =
      2 ^ i * (-(n : ℝ) / d) + 2 ^ i * (-(n : ℝ) / d) by ring, Real.exp_add, ← pow_two]
    exact square_bounds hs ih

theorem enclose_correct {s n d b : ℕ} (hs : 0 < s) (hd : 0 < d) (h : n ≤ d * 2 ^ b) :
    Contains s (enclose s n d b) (exp (-(n : ℝ) / d)) := by
  have h' := refine_bounds hs (show 0 < d * 2 ^ b by positivity) h b
  rw [Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat,
      show (2 : ℝ) ^ b * (-(n : ℝ) / (d * 2 ^ b)) = -(n : ℝ) / d by field_simp] at h'
  exact h'

set_option exponentiation.threshold 512 in
theorem bounds_correct {n : ℕ} (h : n ≤ 64 * unit) :
    Contains scale (bounds n) (exp (-(n : ℝ) / unit)) := by
  apply enclose_correct (by unfold scale; exact Nat.two_pow_pos _) (by decide)
  exact h.trans (by decide)

#print axioms enclose_correct
#print axioms bounds_correct
end Refinement437.ExpInterval
