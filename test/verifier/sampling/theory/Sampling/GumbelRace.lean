module
public import Sampling.Laws

@[expose] public section
noncomputable section

namespace Sampling.Gumbel
open Real

/-- With logits log r and zero the second score wins iff u < v^r.
    A tie belongs to the first token. Both random points are positive
    and strictly below one, including after any lower clamp. -/
theorem second_wins (r : ℕ) (hr : 0 < r)
    {u v : ℝ} (hu : 0 < u) (hu' : u < 1) (hv : 0 < v) (hv' : v < 1) :
    log (r:ℝ) + noise u < noise v ↔ u < v^r := by
  have h1 : 0 < -log u := neg_pos.mpr (log_neg hu hu')
  have h2 : 0 < -log v := neg_pos.mpr (log_neg hv hv')
  have h3 : 0 < (r:ℝ) := by exact_mod_cast hr
  have h4 := mul_pos h3 h2
  have eq : log (r:ℝ) + noise u < noise v ↔
      log ((r:ℝ) * (-log v)) < log (-log u) := by
    rw [log_mul h3.ne' h2.ne']
    unfold noise
    constructor <;> intro h <;> linarith
  rw [eq, log_lt_log_iff h4 h1, ← log_lt_log_iff hu (pow_pos hv r), log_pow]
  rw [mul_neg, neg_lt_neg_iff]

/-- One instance with a floor at one ten-millionth. These are inequalities
    about real scores for given coins, not a GPU log approximation. -/
theorem lower_clamp_changes_winner :
    log (2:ℝ) + noise (1/16777216) < noise (5305/16777216) ∧
    ¬ (log (2:ℝ) + noise (1/10000000) < noise (5305/16777216)) := by
  have aux (a : ℝ) (ha : 0 < a) (hb : a < 1) :
      log (2:ℝ) + noise a < noise (5305/16777216) ↔
      a < (5305/16777216:ℝ)^2 := by
    simpa using second_wins 2 (by decide) ha hb
      (show (0:ℝ) < 5305/16777216 by norm_num) (by norm_num)
  rw [aux _ (by norm_num) (by norm_num), aux _ (by norm_num) (by norm_num)]
  norm_num

end Sampling.Gumbel
end
