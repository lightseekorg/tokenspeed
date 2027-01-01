import Refinement437.Sampling.ExpBounds

/- Reference semantics use the actual, exactly representable FP32 differences.
   The enclosure theorem is imported from Refinement437.Sampling.ExpBounds. -/
namespace Refinement437.MinP
open Refinement437.ExpInterval
set_option maxRecDepth 65536
set_option maxHeartbeats 12000000

theorem typical : Real.exp (-(363409 : ℝ) / 524288) < 1 / 2 := by
  have h := (enclose_correct (s := 2 ^ 80) (n := 363409) (d := 524288) (b := 32)
    (by decide) (by decide) (by decide)).2
  have cert : (enclose (2 ^ 80) 363409 524288 32).2 * 2 < 2 ^ 80 := by decide +kernel
  apply lt_of_le_of_lt h
  apply (div_lt_div_iff₀ (by positivity) (by norm_num)).mpr
  rw [one_mul]
  exact_mod_cast cert

theorem cold : Real.exp (-1) < 2 / 5 := by
  have h := (enclose_correct (s := 2 ^ 80) (n := 1) (d := 1) (b := 32)
    (by decide) (by decide) (by decide)).2
  have cert : (enclose (2 ^ 80) 1 1 32).2 * 5 < 2 * 2 ^ 80 := by decide +kernel
  simp only [Nat.cast_one, div_one] at h
  apply lt_of_le_of_lt h
  apply (div_lt_div_iff₀ (by positivity) (by norm_num)).mpr
  exact_mod_cast cert

theorem shifted_gap : ((11 : ℝ) + 160879 / 524288) - 12 = -(363409 : ℝ) / 524288 := by norm_num

#print axioms typical
#print axioms cold
#print axioms shifted_gap
end Refinement437.MinP
