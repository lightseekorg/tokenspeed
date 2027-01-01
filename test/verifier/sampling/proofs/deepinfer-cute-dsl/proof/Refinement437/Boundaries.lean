import Refinement437.Sampling.ExpBounds

/- The device observations are external. The inequalities below are exact
   theorems about the real target for the actual dyadic inputs. -/
noncomputable section
namespace Refinement437.Boundaries
open Refinement437.ExpInterval
set_option maxRecDepth 50000
set_option maxHeartbeats 10000000

theorem enclosure {n d lo hi : ℕ} (den : 0 < d) (lim : n ≤ d * 2 ^ 32)
    (l : lo * 2 ^ 80 ≤ (enclose (2 ^ 80) n d 32).1 * 10 ^ 10)
    (u : (enclose (2 ^ 80) n d 32).2 * 10 ^ 10 ≤ hi * 2 ^ 80) :
    lo / (10 ^ 10 : ℝ) ≤ Real.exp (-(n : ℝ) / d) ∧ Real.exp (-(n : ℝ) / d) ≤ hi / (10 ^ 10 : ℝ) := by
  obtain ⟨a, b⟩ := enclose_correct (by decide : 0 < 2 ^ 80) den lim
  constructor
  · apply le_trans _ a
    apply (div_le_div_iff₀ (by norm_num) (by positivity)).mpr
    exact_mod_cast l
  · apply le_trans b
    apply (div_le_div_iff₀ (by positivity) (by norm_num)).mpr
    exact_mod_cast u

def m := Real.exp (-(1453635 : ℝ) / 2097152) -- exp of the FP32 logit at IDs 4 and 5
def t := Real.exp (-17)
def p := (16777215 : ℝ) / 33554432
def total := 1 + 2 * m + 5 * t

/-- The ideal sorted prefix crosses at ID 4. With equal logits the
    specified tie-break orders lower IDs first. A singleton policy loses
    more than 0.33333332 of the conditional target mass on event {4}. -/
theorem eight_logits :
    1 / total < p ∧ p < (1 + m) / total ∧
    (33333332 : ℝ) / 100000000 < m / (1 + m) ∧ m / (1 + m) < 1 / 3 := by
  have hm : (4999999990 : ℝ) / 10 ^ 10 ≤ m ∧ m ≤ (4999999992 : ℝ) / 10 ^ 10 := by
    unfold m
    exact enclosure (n := 1453635) (d := 2097152) (lo := 4999999990) (hi := 4999999992)
      (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  have ht : (413 : ℝ) / 10 ^ 10 ≤ t ∧ t ≤ (415 : ℝ) / 10 ^ 10 := by
    have h := enclosure (n := 17) (d := 1) (lo := 413) (hi := 415)
      (by decide) (by decide) (by decide +kernel) (by decide +kernel)
    norm_num [t] at h ⊢
    exact h
  have ht0 : 0 < total := by unfold total; linarith
  have hm0 : 0 < 1 + m := by linarith
  rw [div_lt_iff₀ ht0, lt_div_iff₀ ht0, lt_div_iff₀ hm0, div_lt_iff₀ hm0]
  unfold p total
  constructor
  · linarith
  · exact ⟨by linarith, by linarith, by linarith⟩

-- The two printed values are from the unfiltered control row of the
-- device probe. This proof checks the integer budget given those values.
theorem cutoff_witness :
    1073741696 < 16777215 * 2 ^ 31 / 33554432 + 1 ∧
    16777215 * 2 ^ 31 / 33554432 + 1 ≤ 1073741824 := by decide +kernel

-- Both logits are finite in FP32, but the gap exceeds the RN overflow
-- midpoint. At T=2^126 the gap in real arithmetic is exactly four.
theorem extreme :
    (2 : ℕ) ^ 127 + 2 ^ 127 > 2 ^ 128 - 2 ^ 103 ∧
    ((2 : ℝ) ^ 127 - (-(2 : ℝ) ^ 127)) / 2 ^ 126 = 4 ∧
    (17986 : ℝ) / 1000000 < Real.exp (-4) / (1 + Real.exp (-4)) := by
  have h := enclosure (n := 4) (d := 1) (lo := 183156388) (hi := 183156391)
    (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  norm_num at h
  refine ⟨by decide +kernel, by norm_num, ?_⟩
  apply (lt_div_iff₀ (by positivity)).mpr
  linarith

#print axioms eight_logits
#print axioms cutoff_witness
#print axioms extreme
end Refinement437.Boundaries
