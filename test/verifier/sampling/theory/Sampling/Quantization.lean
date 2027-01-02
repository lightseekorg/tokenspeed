module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real

@[expose] public section

/-! Fixed-point weight quantization and binary32 unit representations.
Bounds the total-variation error introduced solely by quantizing normalized
probabilities to 31-bit integer weights capped at `2^31 - 1`. -/
namespace Sampling.Quantization
open Finset

def scale : ℝ := 2147483648
noncomputable def w (x : ℝ) : ℝ := min (↑⌊scale * x⌋₊) (scale - 1)

/-- Every finite nonnegative binary32 value in `[0, 1]` has an exact integer
encoding in units of `2^(-149)` (subnormals and smallest normals share shift 0). -/
def Binary32Unit (u : Nat) : Prop :=
  u ≤ 2 ^ 149 ∧ ∃ m e : Nat, m < 2 ^ 24 ∧ (e = 0 ∨ 2 ^ 23 ≤ m) ∧ u = m * 2 ^ e

theorem predecessor {u : Nat} (h : Binary32Unit u) :
    u = 2 ^ 149 ∨ u ≤ 2 ^ 149 - 2 ^ 125 := by
  obtain ⟨hu, m, e, hm, h0, eq⟩ := h
  by_cases lo : e ≤ 125
  · have cap := Nat.mul_le_mul (show m ≤ 2 ^ 24 - 1 by omega)
      (Nat.pow_le_pow_right (by decide : 0 < 2) lo)
    right
    omega
  · have lower := Nat.mul_le_mul (show 2 ^ 23 ≤ m by omega)
      (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 126 ≤ e))
    left
    omega

/-- Exact integer quantized weight `min (u / 2^118) (2^31 - 1)` from binary32 units. -/
def units (u : Nat) : Nat := min (u / 2 ^ 118) (2 ^ 31 - 1)

/-- Exact real probability represented by `u` units of `2^(-149)`. -/
noncomputable def val (u : Nat) : ℝ := (u : ℝ) / (2 ^ 149 : ℝ)

theorem units_pos_iff {u : Nat} (h : Binary32Unit u) :
    units u > 0 ↔ u ≥ 2 ^ 118 := by
  have _ := h.1
  unfold units
  omega

/-- Exact characterization of the `2^(-31)` quantization floor: a binary32
probability floors to zero weight if and only if its real value is strictly
below `2^(-31)`. -/
theorem units_eq_zero_iff {u : Nat} (h : Binary32Unit u) :
    units u = 0 ↔ val u < (1 : ℝ) / 2 ^ 31 := by
  have h1 : units u = 0 ↔ u < 2 ^ 118 := by
    have hp := units_pos_iff h
    omega
  rw [h1]
  unfold val
  have hpos : (0 : ℝ) < (2 ^ 149 : ℝ) := by positivity
  rw [div_lt_iff₀ hpos]
  have hpow : (1 : ℝ) / 2 ^ 31 * (2 ^ 149 : ℝ) = ((2 ^ 118 : Nat) : ℝ) := by norm_num
  rw [hpow, Nat.cast_lt]

/-- Every finite binary32 probability in `[2^(-31), 10^(-7)]` maps to a strictly
positive integer weight in `[1, 215]`, preserving full support across the
sub-`10^(-7)` tail where clamped Gumbel-Max saturates. -/
theorem deepinfer_tail_strictly_deeper_than_gumbel_clamp {u : Nat} (hu : Binary32Unit u)
    (hlo : (1 : ℝ) / 2 ^ 31 ≤ val u) (hhi : val u ≤ 1 / 10000000) :
    1 ≤ units u ∧ (units u : ℝ) ≤ 215 := by
  have hpos : (0 : ℝ) < (2 ^ 149 : ℝ) := by positivity
  have hu_ge : 2 ^ 118 ≤ u := by
    unfold val at hlo
    rw [le_div_iff₀ hpos] at hlo
    have hpow : (1 : ℝ) / 2 ^ 31 * (2 ^ 149 : ℝ) = ((2 ^ 118 : Nat) : ℝ) := by norm_num
    rw [hpow] at hlo
    exact_mod_cast hlo
  have hu_le : u * 10000000 ≤ 2 ^ 149 := by
    unfold val at hhi
    rw [div_le_iff₀ hpos] at hhi
    have hmul : (u : ℝ) * 10000000 ≤ (2 ^ 149 : ℝ) := by linarith
    exact_mod_cast hmul
  have hq_le : u / 2 ^ 118 ≤ 215 := by
    have h1 : (u / 2 ^ 118) * 2 ^ 118 ≤ u := Nat.div_mul_le_self u (2 ^ 118)
    have h2 : (u / 2 ^ 118) * (2 ^ 118 * 10000000) ≤ u * 10000000 := by
      rw [← Nat.mul_assoc]
      exact Nat.mul_le_mul_right 10000000 h1
    have h3 : (u / 2 ^ 118) * (2 ^ 118 * 10000000) ≤ 2 ^ 149 := le_trans h2 hu_le
    have h4 : 2 ^ 149 < 216 * (2 ^ 118 * 10000000) := by decide
    by_contra hgt
    have h5 : 216 * (2 ^ 118 * 10000000) ≤ (u / 2 ^ 118) * (2 ^ 118 * 10000000) :=
      Nat.mul_le_mul_right _ (by omega)
    omega
  have hpos_u : 0 < units u := (units_pos_iff hu).mpr hu_ge
  have hle_u : units u ≤ 215 := le_trans (Nat.min_le_left _ _) hq_le
  exact ⟨hpos_u, by exact_mod_cast hle_u⟩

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

/-- Total variation error of fixed-point quantization on any normalized input row. -/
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

#print axioms predecessor
#print axioms units_pos_iff
#print axioms units_eq_zero_iff
#print axioms deepinfer_tail_strictly_deeper_than_gumbel_clamp
#print axioms tv
end Sampling.Quantization
end
