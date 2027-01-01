module

public import Sampling.CDF

@[expose] public section

/-! Two cross-backend contracts, stated entirely in real arithmetic. -/
noncomputable section
namespace Sampling.Rejection

def accepted (p q : ℝ) : ℝ := q * min 1 (p / q)
def residual (p q : ℝ) : ℝ := max (p - q) 0

theorem decompose {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    accepted p q + residual p q = p := by
  unfold accepted residual
  rcases hq.eq_or_lt with rfl | h
  · simp [max_eq_left hp]
  rcases le_total p q with h' | h'
  · rw [min_eq_right ((div_le_iff₀ h).mpr (by simpa using h')), mul_div_cancel₀ _ h.ne',
        max_eq_right (by linarith), add_zero]
  · rw [min_eq_left ((le_div_iff₀ h).mpr (by simpa using h')), max_eq_left (by linarith)]
    ring

/-- The probability of rejecting the proposal equals total residual mass. -/
theorem mass {n : ℕ} (p q : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (p1 : ∑ i, p i = 1) (q1 : ∑ i, q i = 1) :
    (∑ i, (q i - accepted (p i) (q i))) = ∑ i, residual (p i) (q i) := by
  have h : ∑ i, (accepted (p i) (q i) + residual (p i) (q i)) = 1 := by
    simpa only [fun i => decompose (hp i) (hq i)] using p1
  rw [Finset.sum_add_distrib] at h
  rw [Finset.sum_sub_distrib, q1]
  linarith

/-- A proposal sampled from q, accepted by the standard min(1,p/q) rule,
followed on rejection by an independent normalized residual draw, has law p.
When the residual is zero we may specify any fallback law. -/
theorem output_law {n : ℕ} (p q fallback : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (p1 : ∑ i, p i = 1) (q1 : ∑ i, q i = 1) (i : Fin n) :
    let r := ∑ j, residual (p j) (q j)
    let reject := ∑ j, (q j - accepted (p j) (q j))
    accepted (p i) (q i) + reject *
      (if r = 0 then fallback i else residual (p i) (q i) / r) = p i := by
  dsimp only
  rw [mass p q hp hq p1 q1]
  split
  · rename_i hz
    have hzero := (Finset.sum_eq_zero_iff_of_nonneg
      (s := Finset.univ) (f := fun j => residual (p j) (q j))
      (fun j _ => le_max_right _ _)).mp hz i (Finset.mem_univ i)
    simpa only [hz, zero_mul, hzero] using decompose (hp i) (hq i)
  · rename_i hn
    rw [mul_div_cancel₀ _ hn]
    exact decompose (hp i) (hq i)

end Sampling.Rejection

namespace Sampling.Gumbel
open Real

def noise (u : ℝ) : ℝ := -log (-log u)
def InRange (u : ℝ) : Prop := 1 / 10000000 ≤ u ∧ u ≤ 1 - 1 / 16777216

private theorem exp17 : (16777216 : ℝ) < exp 17 := by
  have h := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le 17
  rw [← Real.exp_natCast_mul] at h
  norm_num at h
  linarith

private theorem exp3 : (17 : ℝ) < exp 3 := by
  have h := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le 3
  rw [← Real.exp_natCast_mul] at h
  norm_num at h
  linarith

theorem noise_bounds {u : ℝ} (hu : InRange u) : -3 < noise u ∧ noise u < 17 := by
  have hu0 : 0 < u := by linarith [hu.1]
  have hn : exp (-17) < 1 / 16777216 := by
    rw [exp_neg, inv_lt_iff_one_lt_mul₀ (exp_pos _)]
    linarith [exp17]
  have hl : -17 < log u := (lt_log_iff_exp_lt hu0).mpr (by linarith [hu.1])
  have hb : 1 / 16777216 ≤ -log u := by linarith [hu.2, log_le_sub_one_of_pos hu0]
  have hp : 0 < -log u := by linarith
  have h1 := (log_lt_iff_lt_exp hp).mpr (show -log u < exp 3 by linarith [exp3])
  have h2 := (lt_log_iff_exp_lt hp).mpr (hn.trans_le hb)
  unfold noise
  constructor <;> linarith

/-- Conditional on the stated uniform endpoints, a token 20 scaled logits
below another cannot win, even though its exact two-token mass is positive. -/
theorem unreachable {x y u v : ℝ} (gap : 20 ≤ x - y)
    (hu : InRange u) (hv : InRange v) :
    y + noise v < x + noise u ∧ 0 < exp y / (exp x + exp y) := by
  constructor
  · linarith [(noise_bounds hu).1, (noise_bounds hv).2]
  · exact div_pos (exp_pos _) (add_pos (exp_pos _) (exp_pos _))

end Sampling.Gumbel
end
