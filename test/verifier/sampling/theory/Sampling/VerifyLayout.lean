module

public import Sampling.ExpBounds
public import Sampling.Quantization
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum

@[expose] public section

/-! Formal verification of adaptive speculative verification layout invariants:
1. Nonnegative IEEE-754 binary32 order preservation, exact round-to-nearest-even
   (RNE) rounding, and sequential FP32 survival-product monotonicity.
2. Strict 64-bit sort-key ordering and contiguous prefix allocation under
   descending gain keys with lowest-index tie-breaking.
3. First-principles proof (from `Real.exp` via `ExpInterval.enclose_correct`)
   that sequential FP32 survival products (`[[2, 1, -2], [-2, 1, 2]]`) differ
   by `+1 ULP` from a wider running product, strictly separating their top-`k`
   tie-break allocations.
4. Packed CSR row-coordinate bijection (`packed_row_coordinates_bijection`),
   shortened-boundary target-only bonus draw invariant, and empty-interval
   no-commit invariant. -/
namespace Sampling.VerifyLayout
open ExpInterval Sampling.Quantization
set_option maxRecDepth 80000
set_option maxHeartbeats 12000000

/-! ### Part 1: Nonnegative IEEE-754 Binary32 Bit-Order & Exact RNE -/

def f32Inf : Nat := 0x7f800000
def f32One : Nat := 0x3f800000

/-- Exact real value of a nonnegative finite IEEE-754 binary32 word `u < 0x7f800000`. -/
noncomputable def f32Val (u : Nat) : ℝ :=
  if u / 2 ^ 23 = 0 then ((u % 2 ^ 23 : Nat) : ℝ) * ((2 : ℝ) ^ (149 : ℕ))⁻¹
  else ((2 ^ 23 + u % 2 ^ 23 : Nat) : ℝ) * (2 : ℝ) ^ (((u / 2 ^ 23 : Nat) : ℤ) - 150)

/-- Integer encoding of a nonnegative finite binary32 word `u ≤ 0x3f800000`
in units of `2^(-149)`. -/
def f32Units (u : Nat) : Nat :=
  let e := u / 2 ^ 23
  let f := u % 2 ^ 23
  if e = 0 then f else (2 ^ 23 + f) * 2 ^ (e - 1)

theorem f32Units_is_Binary32Unit {u : Nat} (hu : u ≤ f32One) :
    Binary32Unit (f32Units u) := by
  unfold Binary32Unit f32Units f32One at *
  dsimp only
  have hf : u % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt u (by decide)
  have he : u / 2 ^ 23 ≤ 127 := by omega
  by_cases he0 : u / 2 ^ 23 = 0
  · simp only [he0, ite_true]
    refine ⟨by omega, u % 2 ^ 23, 0, by omega, Or.inl rfl, by simp⟩
  · simp only [he0, ite_false]
    by_cases he127 : u / 2 ^ 23 = 127
    · have hf0 : u % 2 ^ 23 = 0 := by omega
      rw [he127, hf0]
      refine ⟨by decide, 2 ^ 23, 126, by decide, Or.inr le_rfl, by simp⟩
    · have he_le : u / 2 ^ 23 - 1 ≤ 125 := by omega
      have hpow : 2 ^ (u / 2 ^ 23 - 1) ≤ 2 ^ 125 := Nat.pow_le_pow_right (by decide : 0 < 2) he_le
      have hle : (2 ^ 23 + u % 2 ^ 23) * 2 ^ (u / 2 ^ 23 - 1) ≤ (2 ^ 24 - 1) * 2 ^ 125 :=
        Nat.mul_le_mul (by omega) hpow
      have hcap : (2 ^ 24 - 1) * 2 ^ 125 ≤ 2 ^ 149 := by decide
      exact ⟨le_trans hle hcap, 2 ^ 23 + u % 2 ^ 23, u / 2 ^ 23 - 1,
        by omega, Or.inr (by omega), rfl⟩

theorem f32Val_eq_val_units {u : Nat} (hu : u ≤ f32One) :
    f32Val u = val (f32Units u) := by
  unfold f32Val val f32Units f32One at *
  dsimp only
  have he : u / 2 ^ 23 ≤ 127 := by omega
  by_cases he0 : u / 2 ^ 23 = 0
  · simp only [he0, ite_true, div_eq_mul_inv]
  · simp only [he0, ite_false]
    have h2ne : (2 : ℝ) ≠ 0 := by norm_num
    have hexp : (((u / 2 ^ 23 : Nat) : ℤ) - 150) =
        (((u / 2 ^ 23 - 1 : Nat) : ℤ)) - ((149 : Nat) : ℤ) := by omega
    rw [hexp, zpow_sub₀ h2ne, zpow_natCast, zpow_natCast, Nat.cast_mul, Nat.cast_pow,
      Nat.cast_ofNat]
    ring

theorem f32Val_nonneg (u : Nat) : 0 ≤ f32Val u := by
  unfold f32Val
  split <;> positivity

theorem f32Val_zero : f32Val 0 = 0 := by
  simp [f32Val]

theorem f32Val_one : f32Val f32One = 1 := by
  unfold f32Val f32One
  norm_num

private theorem f32Val_step (u : Nat) (_hu : u + 1 < f32Inf) :
    f32Val u < f32Val (u + 1) := by
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h149 : (0 : ℝ) < ((2 : ℝ) ^ (149 : ℕ))⁻¹ := inv_pos.mpr (pow_pos h2pos 149)
  unfold f32Val
  have hdiv : (u + 1) / 2 ^ 23 = u / 2 ^ 23 ∨
      ((u + 1) / 2 ^ 23 = u / 2 ^ 23 + 1 ∧ u % 2 ^ 23 = 2 ^ 23 - 1 ∧ (u + 1) % 2 ^ 23 = 0) := by
    by_cases h : u % 2 ^ 23 = 2 ^ 23 - 1
    · right
      refine ⟨by omega, h, by omega⟩
    · left
      omega
  rcases hdiv with hsame | ⟨hnext, hmax, hzero⟩
  · have hm : (u + 1) % 2 ^ 23 = u % 2 ^ 23 + 1 := by omega
    rw [hsame, hm]
    split
    · exact mul_lt_mul_of_pos_right
        (Nat.cast_lt.mpr (show u % 2 ^ 23 < u % 2 ^ 23 + 1 by omega)) h149
    · exact mul_lt_mul_of_pos_right
        (Nat.cast_lt.mpr (show 2 ^ 23 + u % 2 ^ 23 < 2 ^ 23 + (u % 2 ^ 23 + 1) by omega))
        (zpow_pos h2pos _)
  · rw [hnext, hmax, hzero]
    by_cases he : u / 2 ^ 23 = 0
    · simp only [he, ite_true, Nat.zero_add, Nat.one_ne_zero, ite_false, Nat.cast_one]
      have hpow : (2 : ℝ) ^ ((1 : ℤ) - 150) = ((2 : ℝ) ^ (149 : ℕ))⁻¹ := by
        rw [show ((1 : ℤ) - 150) = -((149 : ℕ) : ℤ) by decide, zpow_neg, zpow_natCast]
      rw [hpow]
      exact mul_lt_mul_of_pos_right
        (Nat.cast_lt.mpr (show 2 ^ 23 - 1 < 2 ^ 23 + 0 by omega)) h149
    · have hne : ¬ (u / 2 ^ 23 + 1 = 0) := by omega
      simp only [he, hne, ite_false, Nat.add_zero]
      have hpow : (2 : ℝ) ^ (((u / 2 ^ 23 + 1 : Nat) : ℤ) - 150) =
          (2 : ℝ) * (2 : ℝ) ^ (((u / 2 ^ 23 : Nat) : ℤ) - 150) := by
        rw [Nat.cast_add, Nat.cast_one, show ((u / 2 ^ 23 : Nat) : ℤ) + 1 - 150 =
          (((u / 2 ^ 23 : Nat) : ℤ) - 150) + 1 by omega, zpow_add_one₀ (by norm_num : (2 : ℝ) ≠ 0)]
        ring
      rw [hpow, ← mul_assoc]
      have hlt : ((2 ^ 23 + (2 ^ 23 - 1) : Nat) : ℝ) < ((2 ^ 23 : Nat) : ℝ) * 2 := by
        have hnat : (2 ^ 23 + (2 ^ 23 - 1) : Nat) < (2 ^ 23 * 2 : Nat) := by omega
        have hcast : ((2 ^ 23 + (2 ^ 23 - 1) : Nat) : ℝ) < ((2 ^ 23 * 2 : Nat) : ℝ) :=
          Nat.cast_lt.mpr hnat
        rw [Nat.cast_mul, Nat.cast_ofNat] at hcast
        exact hcast
      exact mul_lt_mul_of_pos_right hlt (zpow_pos h2pos _)

/-- Nonnegative IEEE-754 binary32 bit patterns strictly preserve real order. -/
theorem f32Val_strictMono {a b : Nat} (hb : b < f32Inf) (h : a < b) :
    f32Val a < f32Val b := by
  induction b with
  | zero => exact False.elim (Nat.not_lt_zero a h)
  | succ b ih =>
    by_cases hab : a = b
    · subst hab
      exact f32Val_step a hb
    · exact (ih (by omega) (by omega)).trans (f32Val_step b hb)

theorem f32Val_le_iff {a b : Nat} (ha : a < f32Inf) (hb : b < f32Inf) :
    f32Val a ≤ f32Val b ↔ a ≤ b := by
  constructor
  · intro hle
    by_contra hgt
    exact absurd (f32Val_strictMono ha (by omega)) (not_lt.mpr hle)
  · intro hle
    rcases eq_or_lt_of_le hle with rfl | hlt
    · exact le_rfl
    · exact (f32Val_strictMono hb hlt).le

theorem f32Val_lt_iff {a b : Nat} (ha : a < f32Inf) (hb : b < f32Inf) :
    f32Val a < f32Val b ↔ a < b := by
  constructor
  · intro hlt
    by_contra hge
    exact absurd ((f32Val_le_iff hb ha).mpr (by omega)) (not_le.mpr hlt)
  · exact f32Val_strictMono hb

/-- `IsRNE u x` means nonnegative finite binary32 word `u` is the IEEE-754
round-to-nearest-even rounding of real number `x`. -/
def IsRNE (u : Nat) (x : ℝ) : Prop :=
  u < f32Inf ∧
    ∀ v < f32Inf,
      |x - f32Val u| ≤ |x - f32Val v| ∧
      (|x - f32Val u| = |x - f32Val v| → v ≠ u → u % 2 = 0)

theorem IsRNE.self {u : Nat} (hu : u < f32Inf) : IsRNE u (f32Val u) := by
  refine ⟨hu, fun v hv => ⟨by simp, ?_⟩⟩
  intro heq hne
  simp only [sub_self, abs_zero] at heq
  have hv_eq : f32Val u = f32Val v := sub_eq_zero.mp (abs_eq_zero.mp heq.symm)
  rcases lt_trichotomy u v with hlt | rfl | hgt
  · exact absurd hv_eq (ne_of_lt (f32Val_strictMono hv hlt))
  · exact absurd rfl hne
  · exact absurd hv_eq (ne_of_gt (f32Val_strictMono hu hgt))

theorem IsRNE.unique {u v : Nat} {x : ℝ} (hu : IsRNE u x) (hv : IsRNE v x) : u = v := by
  by_contra hne
  have hd : |x - f32Val u| = |x - f32Val v| :=
    le_antisymm (hu.2 v hv.1).1 (hv.2 u hu.1).1
  have hu_even : u % 2 = 0 := (hu.2 v hv.1).2 hd (Ne.symm hne)
  have hv_even : v % 2 = 0 := (hv.2 u hu.1).2 hd.symm hne
  wlog hlt : u < v generalizing u v
  · exact this hv hu (Ne.symm hne) hd.symm hv_even hu_even (by omega)
  have hmid_lt : u + 1 < v := by omega
  have hmid_fin : u + 1 < f32Inf := lt_trans hmid_lt hv.1
  have h1 : f32Val u < f32Val (u + 1) := f32Val_strictMono hmid_fin (by omega)
  have h2 : f32Val (u + 1) < f32Val v := f32Val_strictMono hv.1 hmid_lt
  have hmid_x : x = (f32Val u + f32Val v) / 2 := by
    have hneq : f32Val u ≠ f32Val v := ne_of_lt (h1.trans h2)
    rcases abs_eq_abs.mp hd with hsame | hopp
    · linarith
    · linarith
  have hcloser : |x - f32Val (u + 1)| < |x - f32Val u| := by
    rw [hmid_x]
    rw [abs_of_pos (show (f32Val u + f32Val v) / 2 - f32Val u > 0 by linarith)]
    exact abs_lt.mpr ⟨by linarith, by linarith⟩
  linarith [(hu.2 (u + 1) hmid_fin).1]

theorem IsRNE.mono {u v : Nat} {x y : ℝ}
    (hu : IsRNE u x) (hv : IsRNE v y) (hxy : x ≤ y) : u ≤ v := by
  by_contra hgt
  have hlt : v < u := by omega
  have hfv : f32Val v < f32Val u := f32Val_strictMono hu.1 hlt
  have hx_ge : (f32Val v + f32Val u) / 2 ≤ x := by
    have hdu := (hu.2 v hv.1).1
    by_contra hbad
    push Not at hbad
    have h1 : |x - f32Val u| = f32Val u - x := by rw [abs_of_neg (by linarith)]; ring
    have h2 : |x - f32Val v| < f32Val u - x := abs_lt.mpr ⟨by linarith, by linarith⟩
    linarith
  have hy_le : y ≤ (f32Val v + f32Val u) / 2 := by
    have hdv := (hv.2 u hu.1).1
    by_contra hbad
    push Not at hbad
    have h1 : |y - f32Val v| = y - f32Val v := abs_of_pos (by linarith)
    have h2 : |y - f32Val u| < y - f32Val v := abs_lt.mpr ⟨by linarith, by linarith⟩
    linarith
  have heq : x = y := le_antisymm hxy (hy_le.trans hx_ge)
  subst heq
  exact absurd (hu.unique hv) (by omega)

/-- IEEE-754 RNE multiplication by a probability `b ≤ 1.0` never increases `a`. -/
theorem IsRNE.mul_le_left {a b c : Nat} (ha : a < f32Inf) (hb : b ≤ f32One)
    (hc : IsRNE c (f32Val a * f32Val b)) : c ≤ a := by
  have hb_fin : b < f32Inf := lt_of_le_of_lt hb (by decide)
  have hb_le1 : f32Val b ≤ 1 := by
    rw [← f32Val_one]
    exact (f32Val_le_iff hb_fin (by decide)).mpr hb
  have hprod : f32Val a * f32Val b ≤ f32Val a := by
    nlinarith [f32Val_nonneg a]
  exact hc.mono (IsRNE.self ha) hprod

/-- Open midpoint interval implies exact IEEE-754 RNE (for any parity of `u`). -/
theorem IsRNE.of_open_midpoints {u : Nat} {x : ℝ}
    (hpos : 0 < u) (hhi : u + 1 < f32Inf)
    (hlo : (f32Val (u - 1) + f32Val u) / 2 < x)
    (hup : x < (f32Val u + f32Val (u + 1)) / 2) : IsRNE u x := by
  have hu : u < f32Inf := by omega
  refine ⟨hu, fun v hv => ?_⟩
  rcases lt_trichotomy v u with hlt | rfl | hgt
  · have hv_le : f32Val v ≤ f32Val (u - 1) :=
      (f32Val_le_iff hv (by omega)).mpr (by omega)
    have hvu : f32Val (u - 1) < f32Val u := f32Val_strictMono hu (by omega)
    have hstr : |x - f32Val u| < |x - f32Val v| := by
      have hpos_v : 0 < x - f32Val v := by linarith
      rw [abs_of_pos hpos_v]
      exact abs_lt.mpr ⟨by linarith, by linarith⟩
    exact ⟨hstr.le, fun heq _ => absurd heq (ne_of_lt hstr)⟩
  · exact ⟨le_rfl, fun _ hne => absurd rfl hne⟩
  · have hv_ge : f32Val (u + 1) ≤ f32Val v :=
      (f32Val_le_iff hhi hv).mpr (by omega)
    have huv : f32Val u < f32Val (u + 1) := f32Val_strictMono hhi (by omega)
    have hstr : |x - f32Val u| < |x - f32Val v| := by
      have hneg_v : x - f32Val v < 0 := by linarith
      have habs_v : |x - f32Val v| = f32Val v - x := by rw [abs_of_neg hneg_v]; ring
      rw [habs_v]
      exact abs_lt.mpr ⟨by linarith, by linarith⟩
    exact ⟨hstr.le, fun heq _ => absurd heq (ne_of_lt hstr)⟩

/-- Closed midpoint interval implies exact IEEE-754 RNE when `u` is even. -/
theorem IsRNE.of_even_midpoints {u : Nat} {x : ℝ}
    (hpos : 0 < u) (hhi : u + 1 < f32Inf) (heven : u % 2 = 0)
    (hlo : (f32Val (u - 1) + f32Val u) / 2 ≤ x)
    (hup : x ≤ (f32Val u + f32Val (u + 1)) / 2) : IsRNE u x := by
  have hu : u < f32Inf := by omega
  refine ⟨hu, fun v hv => ?_⟩
  rcases lt_trichotomy v u with hlt | rfl | hgt
  · have hv_le : f32Val v ≤ f32Val (u - 1) :=
      (f32Val_le_iff hv (by omega)).mpr (by omega)
    have hvu : f32Val (u - 1) < f32Val u := f32Val_strictMono hu (by omega)
    have hle : |x - f32Val u| ≤ |x - f32Val v| := by
      have hnonneg_v : 0 ≤ x - f32Val v := by linarith
      rw [abs_of_nonneg hnonneg_v]
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    exact ⟨hle, fun _ _ => heven⟩
  · exact ⟨le_rfl, fun _ hne => absurd rfl hne⟩
  · have hv_ge : f32Val (u + 1) ≤ f32Val v :=
      (f32Val_le_iff hhi hv).mpr (by omega)
    have huv : f32Val u < f32Val (u + 1) := f32Val_strictMono hhi (by omega)
    have hle : |x - f32Val u| ≤ |x - f32Val v| := by
      have hnonpos_v : x - f32Val v ≤ 0 := by linarith
      have habs_v : |x - f32Val v| = f32Val v - x := by rw [abs_of_nonpos hnonpos_v]; ring
      rw [habs_v]
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    exact ⟨hle, fun _ _ => heven⟩

/-! ### Part 2: Sequential FP32 Survival Monotonicity & Sort-Key Prefix Order -/

/-- A sequence of binary32 survival products `s` obtained from probabilities `p`
with `p j ≤ 1.0` via sequential IEEE-754 RNE multiplication. -/
structure SeqFP32Survival (D : Nat) (p s : Fin D → Nat) : Prop where
  prob_le_one : ∀ j : Fin D, p j ≤ f32One
  head : ∀ h : 0 < D, s ⟨0, h⟩ = p ⟨0, h⟩
  step : ∀ j : Nat, ∀ h : j + 1 < D,
    IsRNE (s ⟨j + 1, h⟩) (f32Val (s ⟨j, by omega⟩) * f32Val (p ⟨j + 1, h⟩))

/-- Every sequential FP32 survival step stays `≤ 1.0` and is monotonically
non-increasing in both `uint32` bit pattern and exact real value. -/
theorem survival_le_one {D : Nat} {p s : Fin D → Nat}
    (hs : SeqFP32Survival D p s) : ∀ j : Fin D, s j ≤ f32One := by
  intro ⟨j, hj⟩
  induction j with
  | zero =>
    rw [hs.head hj]
    exact hs.prob_le_one ⟨0, hj⟩
  | succ j ih =>
    have hprev := ih (by omega)
    have hprev_fin : s ⟨j, by omega⟩ < f32Inf := lt_of_le_of_lt hprev (by decide)
    exact (IsRNE.mul_le_left hprev_fin (hs.prob_le_one ⟨j + 1, hj⟩) (hs.step j hj)).trans hprev

theorem survival_monotone {D : Nat} {p s : Fin D → Nat}
    (hs : SeqFP32Survival D p s) {j₁ j₂ : Fin D} (hle : j₁.val ≤ j₂.val) :
    s j₂ ≤ s j₁ ∧ f32Val (s j₂) ≤ f32Val (s j₁) := by
  have hbits : s j₂ ≤ s j₁ := by
    rcases j₁ with ⟨a, ha⟩
    rcases j₂ with ⟨b, hb⟩
    dsimp only at hle ⊢
    induction b with
    | zero =>
      have : a = 0 := by omega
      subst this
      exact le_rfl
    | succ b ih =>
      by_cases hab : a = b + 1
      · subst hab; exact le_rfl
      · have hprev_le := ih (by omega) (by omega)
        have hprev_fin : s ⟨b, by omega⟩ < f32Inf :=
          lt_of_le_of_lt (survival_le_one hs ⟨b, by omega⟩) (by decide)
        have hstep := IsRNE.mul_le_left hprev_fin (hs.prob_le_one ⟨b + 1, hb⟩) (hs.step b hb)
        exact hstep.trans hprev_le
  have h1 : s j₁ < f32Inf := lt_of_le_of_lt (survival_le_one hs j₁) (by decide)
  have h2 : s j₂ < f32Inf := lt_of_le_of_lt (survival_le_one hs j₂) (by decide)
  exact ⟨hbits, (f32Val_le_iff h2 h1).mpr hbits⟩

/-- 64-bit descending-gain / lowest-index sort key:
`(gainBits << 32) | (0xFFFFFFFF - index)`. -/
def sortKey (gainBits index : Nat) : Nat :=
  gainBits * 2 ^ 32 + (0xFFFFFFFF - index)

theorem sortKey_strict_desc_of_le {g₁ g₂ i₁ i₂ : Nat}
    (hg : g₂ ≤ g₁) (hi : i₁ < i₂) (hbound : i₂ < 2 ^ 32) :
    sortKey g₂ i₂ < sortKey g₁ i₁ := by
  unfold sortKey
  have hmul : g₂ * 2 ^ 32 ≤ g₁ * 2 ^ 32 := Nat.mul_le_mul_right (2 ^ 32) hg
  omega

/-- Within every request `r` (finite monotone survival or non-finite `+inf` row),
the 64-bit sort keys strictly decrease across draft columns `0 .. D-1`. -/
theorem sortKey_row_strict_desc {D : Nat} (gain : Fin D → Nat)
    (hmono : ∀ j₁ j₂ : Fin D, j₁.val ≤ j₂.val → gain j₂ ≤ gain j₁)
    (r : Nat) {j₁ j₂ : Fin D} (hlt : j₁.val < j₂.val) (hbound : r * D + j₂.val < 2 ^ 32) :
    sortKey (gain j₂) (r * D + j₂.val) < sortKey (gain j₁) (r * D + j₁.val) :=
  sortKey_strict_desc_of_le (hmono j₁ j₂ hlt.le) (by omega) hbound

/-- Any threshold cutoff `key ≥ cutoff` selects a contiguous prefix of every request. -/
theorem selected_prefix_downward_closed {D : Nat} (gain : Fin D → Nat)
    (hmono : ∀ j₁ j₂ : Fin D, j₁.val ≤ j₂.val → gain j₂ ≤ gain j₁)
    (r cutoff : Nat) (hbound : r * D + D ≤ 2 ^ 32)
    {j₁ j₂ : Fin D} (hle : j₁.val ≤ j₂.val)
    (hsel : cutoff ≤ sortKey (gain j₂) (r * D + j₂.val)) :
    cutoff ≤ sortKey (gain j₁) (r * D + j₁.val) := by
  rcases eq_or_lt_of_le hle with h | hlt
  · have : j₁ = j₂ := Fin.ext h
    subst this
    exact hsel
  · exact le_trans hsel (le_of_lt (sortKey_row_strict_desc gain hmono r hlt (by omega)))

/-- Non-finite rows (`gain = 0x7f800000 = +inf`) strictly dominate every finite
survival row (`gain ≤ 0x3f800000 = 1.0`), regardless of request/column indices. -/
theorem nonfinite_dominates_finite {gFin iInf iFin : Nat}
    (hfin : gFin ≤ f32One) (hbound : iInf < 2 ^ 32) (hbound2 : iFin < 2 ^ 32) :
    sortKey gFin iFin < sortKey f32Inf iInf := by
  unfold sortKey f32One f32Inf at *
  omega

/-! ### Part 3: First-Principles Sequential-vs-Wider FP32 1-ULP Separation -/

section SequentialFP32Separation

def expNeg2Bits : Nat := 0x3e0a9555
def expNeg1Bits : Nat := 0x3ebc5ab2
def expPos2Bits : Nat := 0x40ec7326

def den2Bits    : Nat := 0x3f9152ab
def den1Bits    : Nat := 0x3faf16ac
def denNeg2Bits : Nat := 0x41063993

def sig2Bits    : Nat := 0x3f617bea
def sig1Bits    : Nat := 0x3f3b26a8
def sigNeg2Bits : Nat := 0x3df420a9

def row0Step1Bits : Nat := 0x3f24d790
def row0Step2Bits : Nat := 0x3d9d327d
def row1Step1Bits : Nat := 0x3db278b9
def row1Step2Bits : Nat := 0x3d9d327e

/-- `exp_f32(-2.0f) = 0x3e0a9555` proved from `Real.exp (-2)` via `enclose_correct`. -/
theorem exp_neg2_rne : IsRNE expNeg2Bits (Real.exp (-2)) := by
  have h := enclose_correct (s := 2 ^ 80) (n := 2) (d := 1) (b := 32)
    (by decide) (by decide) (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_one, div_one] at h
  have certLo : 18164393 * 2 ^ 80 < (enclose (2 ^ 80) 2 1 32).1 * 2 ^ 27 := by decide +kernel
  have certHi : (enclose (2 ^ 80) 2 1 32).2 * 2 ^ 27 < 18164395 * 2 ^ 80 := by decide +kernel
  have hlo : (18164393 : ℝ) / 2 ^ 27 < Real.exp (-2) := by
    apply lt_of_lt_of_le _ h.1
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    exact_mod_cast certLo
  have hhi : Real.exp (-2) < (18164395 : ℝ) / 2 ^ 27 := by
    apply lt_of_le_of_lt h.2
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    exact_mod_cast certHi
  apply IsRNE.of_open_midpoints (by decide) (by decide)
  · have hm : (f32Val (expNeg2Bits - 1) + f32Val expNeg2Bits) / 2 = (18164393 : ℝ) / 2 ^ 27 := by
      unfold f32Val expNeg2Bits; norm_num
    linarith
  · have hm : (f32Val expNeg2Bits + f32Val (expNeg2Bits + 1)) / 2 = (18164395 : ℝ) / 2 ^ 27 := by
      unfold f32Val expNeg2Bits; norm_num
    linarith

/-- `exp_f32(-1.0f) = 0x3ebc5ab2` proved from `Real.exp (-1)` via `enclose_correct`. -/
theorem exp_neg1_rne : IsRNE expNeg1Bits (Real.exp (-1)) := by
  have h := enclose_correct (s := 2 ^ 80) (n := 1) (d := 1) (b := 32)
    (by decide) (by decide) (by decide)
  simp only [Nat.cast_one, div_one] at h
  have certLo : 24687971 * 2 ^ 80 < (enclose (2 ^ 80) 1 1 32).1 * 2 ^ 26 := by decide +kernel
  have certHi : (enclose (2 ^ 80) 1 1 32).2 * 2 ^ 26 < 24687973 * 2 ^ 80 := by decide +kernel
  have hlo : (24687971 : ℝ) / 2 ^ 26 < Real.exp (-1) := by
    apply lt_of_lt_of_le _ h.1
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    exact_mod_cast certLo
  have hhi : Real.exp (-1) < (24687973 : ℝ) / 2 ^ 26 := by
    apply lt_of_le_of_lt h.2
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    exact_mod_cast certHi
  apply IsRNE.of_open_midpoints (by decide) (by decide)
  · have hm : (f32Val (expNeg1Bits - 1) + f32Val expNeg1Bits) / 2 = (24687971 : ℝ) / 2 ^ 26 := by
      unfold f32Val expNeg1Bits; norm_num
    linarith
  · have hm : (f32Val expNeg1Bits + f32Val (expNeg1Bits + 1)) / 2 = (24687973 : ℝ) / 2 ^ 26 := by
      unfold f32Val expNeg1Bits; norm_num
    linarith

/-- `exp_f32(2.0f) = 0x40ec7326` proved from `Real.exp 2 = (Real.exp (-2))⁻¹`. -/
theorem exp_pos2_rne : IsRNE expPos2Bits (Real.exp 2) := by
  have h := enclose_correct (s := 2 ^ 80) (n := 2) (d := 1) (b := 32)
    (by decide) (by decide) (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_one, div_one] at h
  have certLo : 2 ^ 22 * 2 ^ 80 < (enclose (2 ^ 80) 2 1 32).1 * 30991949 := by decide +kernel
  have certHi : (enclose (2 ^ 80) 2 1 32).2 * 30991947 < 2 ^ 22 * 2 ^ 80 := by decide +kernel
  have hinv : Real.exp 2 = (Real.exp (-2))⁻¹ := by
    rw [Real.exp_neg, inv_inv]
  have hpos : 0 < Real.exp (-2) := Real.exp_pos (-2)
  have h1 : (2 : ℝ) ^ 22 / 30991949 < Real.exp (-2) := by
    apply lt_of_lt_of_le _ h.1
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    exact_mod_cast certLo
  have h2 : Real.exp (-2) < (2 : ℝ) ^ 22 / 30991947 := by
    apply lt_of_le_of_lt h.2
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    exact_mod_cast certHi
  have hlo : (30991947 : ℝ) / 2 ^ 22 < Real.exp 2 := by
    rw [hinv, div_lt_iff₀ (by positivity)]
    have h2' := (lt_div_iff₀ (by positivity : (0 : ℝ) < 30991947)).mp h2
    have hmul := mul_lt_mul_of_pos_right h2' (inv_pos.mpr hpos)
    have hcancel : Real.exp (-2) * (30991947 : ℝ) * (Real.exp (-2))⁻¹ = 30991947 := by
      rw [mul_comm (Real.exp (-2)), mul_assoc, mul_inv_cancel₀ hpos.ne', mul_one]
    linarith
  have hhi : Real.exp 2 < (30991949 : ℝ) / 2 ^ 22 := by
    rw [hinv, lt_div_iff₀ (by positivity)]
    have h1' := (div_lt_iff₀ (by positivity : (0 : ℝ) < 30991949)).mp h1
    have hmul := mul_lt_mul_of_pos_right h1' (inv_pos.mpr hpos)
    have hcancel : Real.exp (-2) * (30991949 : ℝ) * (Real.exp (-2))⁻¹ = 30991949 := by
      rw [mul_comm (Real.exp (-2)), mul_assoc, mul_inv_cancel₀ hpos.ne', mul_one]
    linarith
  apply IsRNE.of_open_midpoints (by decide) (by decide)
  · have hm : (f32Val (expPos2Bits - 1) + f32Val expPos2Bits) / 2 = (30991947 : ℝ) / 2 ^ 22 := by
      unfold f32Val expPos2Bits; norm_num
    linarith
  · have hm : (f32Val expPos2Bits + f32Val (expPos2Bits + 1)) / 2 = (30991949 : ℝ) / 2 ^ 22 := by
      unfold f32Val expPos2Bits; norm_num
    linarith

/-- Exact IEEE-754 RNE denominators `1.0f + exp_f32(-s)` and `div_rn(1.0f, denom)`. -/
theorem sig_2_rne :
    IsRNE den2Bits (1 + f32Val expNeg2Bits) ∧ IsRNE sig2Bits (1 / f32Val den2Bits) := by
  constructor
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val den2Bits expNeg2Bits; norm_num
    · unfold f32Val den2Bits expNeg2Bits; norm_num
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val sig2Bits den2Bits; norm_num
    · unfold f32Val sig2Bits den2Bits; norm_num

theorem sig_1_rne :
    IsRNE den1Bits (1 + f32Val expNeg1Bits) ∧ IsRNE sig1Bits (1 / f32Val den1Bits) := by
  constructor
  · apply IsRNE.of_even_midpoints (by decide) (by decide) (by decide)
    · unfold f32Val den1Bits expNeg1Bits; norm_num
    · unfold f32Val den1Bits expNeg1Bits; norm_num
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val sig1Bits den1Bits; norm_num
    · unfold f32Val sig1Bits den1Bits; norm_num

theorem sig_neg2_rne :
    IsRNE denNeg2Bits (1 + f32Val expPos2Bits) ∧ IsRNE sigNeg2Bits (1 / f32Val denNeg2Bits) := by
  constructor
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val denNeg2Bits expPos2Bits; norm_num
    · unfold f32Val denNeg2Bits expPos2Bits; norm_num
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val sigNeg2Bits denNeg2Bits; norm_num
    · unfold f32Val sigNeg2Bits denNeg2Bits; norm_num

/-- Sequential FP32 survival products on `[2, 1, -2]` vs `[-2, 1, 2]` diverge by
exactly `+1 ULP` (`0x3d9d327d` vs `0x3d9d327e`), whereas a wider exact product
rounds identically to `0x3d9d327d` for both permutations. -/
theorem sequential_vs_wider_one_ulp :
    IsRNE row0Step1Bits (f32Val sig2Bits * f32Val sig1Bits) ∧
    IsRNE row0Step2Bits (f32Val row0Step1Bits * f32Val sigNeg2Bits) ∧
    IsRNE row1Step1Bits (f32Val sigNeg2Bits * f32Val sig1Bits) ∧
    IsRNE row1Step2Bits (f32Val row1Step1Bits * f32Val sig2Bits) ∧
    IsRNE row0Step2Bits (f32Val sig2Bits * f32Val sig1Bits * f32Val sigNeg2Bits) ∧
    row1Step2Bits = row0Step2Bits + 1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, by decide⟩
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val row0Step1Bits sig2Bits sig1Bits; norm_num
    · unfold f32Val row0Step1Bits sig2Bits sig1Bits; norm_num
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val row0Step2Bits row0Step1Bits sigNeg2Bits; norm_num
    · unfold f32Val row0Step2Bits row0Step1Bits sigNeg2Bits; norm_num
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val row1Step1Bits sigNeg2Bits sig1Bits; norm_num
    · unfold f32Val row1Step1Bits sigNeg2Bits sig1Bits; norm_num
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val row1Step2Bits row1Step1Bits sig2Bits; norm_num
    · unfold f32Val row1Step2Bits row1Step1Bits sig2Bits; norm_num
  · apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val row0Step2Bits sig2Bits sig1Bits sigNeg2Bits; norm_num
    · unfold f32Val row0Step2Bits sig2Bits sig1Bits sigNeg2Bits; norm_num

/-- Structural descending insertion sort (kernel-reducible for `decide +kernel`). -/
def insertDesc (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≥ y then x :: y :: ys else y :: insertDesc x ys

def sortDesc : List Nat → List Nat
  | [] => []
  | x :: xs => insertDesc x (sortDesc xs)

/-- Executable model of top-`extra` cutoff selection on finite live rows with
per-cell gain bit-patterns. -/
def selectCounts (B D capacity : Nat) (gains : List Nat) : List Nat :=
  let extra := capacity - B
  let keys := (List.range (B * D)).map fun idx => sortKey (gains.getD idx 0) idx
  let ordered := sortDesc keys
  let cutoff := ordered.getD (extra - 1) 0
  (List.range B).map fun r =>
    1 + ((List.range D).filter fun j =>
      extra > 0 ∧ sortKey (gains.getD (r * D + j) 0) (r * D + j) ≥ cutoff).length

def buildIndptr (counts : List Nat) : List Nat :=
  (List.range (counts.length + 1)).map fun i => (counts.take i).sum

def buildRows (D : Nat) (counts : List Nat) : List Nat :=
  (List.range counts.length).flatMap fun r =>
    (List.range (counts.getD r 0)).map fun c => r * (D + 1) + c

def gainsSeqFP32 : List Nat :=
  [sig2Bits, row0Step1Bits, row0Step2Bits, sigNeg2Bits, row1Step1Bits, row1Step2Bits]

def gainsWiderTie : List Nat :=
  [sig2Bits, row0Step1Bits, row0Step2Bits, sigNeg2Bits, row1Step1Bits, row0Step2Bits]

/-- Exact 1-ULP separation on `[[2, 1, -2], [-2, 1, 2]]` with `capacity = 7`:
sequential FP32 awards the 7th query to row 1 (`counts = [3, 4]`,
`indptr = [0, 3, 7]`, `rows = [0, 1, 2, 4, 5, 6, 7]`), whereas a wider running
product ties at step 3 and breaks the tie toward row 0 (`[4, 3]`, `[0, 4, 7]`,
`[0, 1, 2, 3, 4, 5, 6]`). -/
theorem sequential_fp32_tie_break_separation :
    sortKey row0Step2Bits 2 < sortKey row1Step2Bits 5 ∧
    sortKey row0Step2Bits 5 < sortKey row0Step2Bits 2 ∧
    selectCounts 2 3 7 gainsSeqFP32 = [3, 4] ∧
    buildIndptr (selectCounts 2 3 7 gainsSeqFP32) = [0, 3, 7] ∧
    buildRows 3 (selectCounts 2 3 7 gainsSeqFP32) = [0, 1, 2, 4, 5, 6, 7] ∧
    selectCounts 2 3 7 gainsWiderTie = [4, 3] ∧
    buildIndptr (selectCounts 2 3 7 gainsWiderTie) = [0, 4, 7] ∧
    buildRows 3 (selectCounts 2 3 7 gainsWiderTie) = [0, 1, 2, 3, 4, 5, 6] := by
  decide +kernel

end SequentialFP32Separation

/-! ### Part 4: Packed CSR Row-Coordinate Bijection & Upper-Bound Binary Search -/

/-- CSR start offset `indptr[r] = ∑_{i < r} counts[i]`. -/
def csrStart (counts : List Nat) (r : Nat) : Nat := (counts.take r).sum

theorem csrStart_zero (counts : List Nat) : csrStart counts 0 = 0 := rfl

theorem csrStart_length (counts : List Nat) : csrStart counts counts.length = counts.sum := by
  simp [csrStart]

theorem csrStart_succ {counts : List Nat} {r c : Nat} (h : counts[r]? = some c) :
    csrStart counts (r + 1) = csrStart counts r + c := by
  unfold csrStart
  rw [List.take_add_one, h]
  simp

theorem csrStart_mono {counts : List Nat} {a b : Nat} (h : a ≤ b) :
    csrStart counts a ≤ csrStart counts b := by
  induction b with
  | zero =>
    have : a = 0 := by omega
    subst this; exact le_rfl
  | succ b ih =>
    by_cases hab : a ≤ b
    · have h1 := ih hab
      unfold csrStart at *
      rw [List.take_add_one, List.sum_append]
      omega
    · have : a = b + 1 := by omega
      subst this; exact le_rfl

/-- Right-open upper-bound binary search over CSR interval ends `indptr[1..]`. -/
def upperBoundLoop (counts : List Nat) (t lo hi : Nat) : Nat :=
  if lo < hi then
    if csrStart counts ((lo + hi) / 2 + 1) ≤ t then
      upperBoundLoop counts t ((lo + hi) / 2 + 1) hi
    else
      upperBoundLoop counts t lo ((lo + hi) / 2)
  else lo
termination_by hi - lo
decreasing_by all_goals omega

def upperBound (counts : List Nat) (t : Nat) : Nat :=
  min (upperBoundLoop counts t 0 counts.length) (counts.length - 1)

theorem upperBoundLoop_eq (counts : List Nat) (t r : Nat)
    (hr : r < counts.length)
    (hlo : csrStart counts r ≤ t) (hhi : t < csrStart counts (r + 1))
    (lo hi : Nat) (h1 : lo ≤ r) (h2 : r ≤ hi) :
    upperBoundLoop counts t lo hi = r := by
  rw [upperBoundLoop]
  by_cases hlt : lo < hi
  · simp only [hlt, ite_true]
    by_cases hcmp : csrStart counts ((lo + hi) / 2 + 1) ≤ t
    · simp only [hcmp, ite_true]
      have hmid_lt_r : (lo + hi) / 2 < r := by
        by_contra hge
        have := csrStart_mono (counts := counts) (show r + 1 ≤ (lo + hi) / 2 + 1 by omega)
        omega
      exact upperBoundLoop_eq counts t r hr hlo hhi ((lo + hi) / 2 + 1) hi (by omega) h2
    · simp only [hcmp, ite_false]
      have hr_le_mid : r ≤ (lo + hi) / 2 := by
        by_contra hgt
        have := csrStart_mono (counts := counts) (show (lo + hi) / 2 + 1 ≤ r by omega)
        omega
      exact upperBoundLoop_eq counts t r hr hlo hhi lo ((lo + hi) / 2) h1 hr_le_mid
  · simp only [hlt, ite_false]
    omega
termination_by hi - lo
decreasing_by all_goals omega

/-- Existence of a unique non-empty owner interval for every live packed row `t < counts.sum`. -/
theorem exists_owner {counts : List Nat} {t : Nat} (ht : t < counts.sum) :
    ∃ r c, counts[r]? = some c ∧ csrStart counts r ≤ t ∧ t < csrStart counts (r + 1) := by
  induction counts generalizing t with
  | nil => simp at ht
  | cons w ws ih =>
    by_cases h : t < w
    · exact ⟨0, w, rfl, by simp [csrStart], by simp [csrStart, h]⟩
    · simp only [List.sum_cons] at ht
      obtain ⟨r, c, hrc, hlo, hhi⟩ := ih (t := t - w) (by omega)
      refine ⟨r + 1, c, by simpa using hrc, ?_, ?_⟩
      · simp only [csrStart, List.take_succ_cons, List.sum_cons] at hlo ⊢
        omega
      · simp only [csrStart, List.take_succ_cons, List.sum_cons] at hhi ⊢
        omega

def packedOwner (counts : List Nat) (t : Nat) : Nat := upperBound counts t
def packedLocal (counts : List Nat) (t : Nat) : Nat := t - csrStart counts (packedOwner counts t)
def packedLive (counts : List Nat) (t : Nat) : Bool := decide (t < counts.sum)
def packRow (counts : List Nat) (r c : Nat) : Nat := csrStart counts r + c
def sourceRow (W r c : Nat) : Nat := r * W + c

theorem packedOwner_at {counts : List Nat} {r c col : Nat}
    (hr : counts[r]? = some c) (hcol : col < c) :
    packedOwner counts (packRow counts r col) = r := by
  have hlen : r < counts.length := (List.getElem?_eq_some_iff.mp hr).1
  have hlo : csrStart counts r ≤ packRow counts r col := by unfold packRow; omega
  have hhi : packRow counts r col < csrStart counts (r + 1) := by
    rw [csrStart_succ hr]; unfold packRow; omega
  unfold packedOwner upperBound
  rw [upperBoundLoop_eq counts (packRow counts r col) r hlen hlo hhi 0 counts.length
    (Nat.zero_le _) (le_of_lt hlen)]
  omega

/-- Bijection between live packed rows `{t | t < counts.sum}` and valid
`(owner, local)` pairs `{(r, c) | r < B ∧ c < counts[r]}`. -/
theorem packed_row_coordinates_bijection (counts : List Nat) :
    (∀ t, t < counts.sum →
      let r := packedOwner counts t
      let c := packedLocal counts t
      ∃ w, counts[r]? = some w ∧ c < w ∧ packRow counts r c = t ∧ packedLive counts t = true) ∧
    (∀ r c w, counts[r]? = some w → c < w →
      let t := packRow counts r c
      t < counts.sum ∧ packedOwner counts t = r ∧ packedLocal counts t = c ∧
      packedLive counts t = true) := by
  constructor
  · intro t ht
    obtain ⟨r, w, hr, hlo, hhi⟩ := exists_owner ht
    have hlen : r < counts.length := (List.getElem?_eq_some_iff.mp hr).1
    have hown : packedOwner counts t = r := by
      unfold packedOwner upperBound
      rw [upperBoundLoop_eq counts t r hlen hlo hhi 0 counts.length (Nat.zero_le _) (le_of_lt hlen)]
      omega
    have hsucc := csrStart_succ hr
    refine ⟨w, ?_, ?_, ?_, ?_⟩
    · simpa [hown] using hr
    · simp only [packedLocal, hown]; omega
    · simp only [packRow, packedLocal, hown]; omega
    · simp [packedLive, ht]
  · intro r c w hr hc
    have hown := packedOwner_at hr hc
    have hsucc := csrStart_succ hr
    have hlen : r < counts.length := (List.getElem?_eq_some_iff.mp hr).1
    have htot : csrStart counts (r + 1) ≤ counts.sum := by
      rw [← csrStart_length]
      exact csrStart_mono (by omega)
    refine ⟨by unfold packRow; omega, hown, ?_, ?_⟩
    · unfold packedLocal; rw [hown]; unfold packRow; omega
    · simp only [packedLive, decide_eq_true_eq]; unfold packRow; omega

/-- `sourceRow W r c = r * W + c` is injective and stays within `[0, B * W)`. -/
theorem sourceRow_injective_and_bounded {B W r₁ c₁ r₂ c₂ : Nat}
    (hr₁ : r₁ < B) (hc₁ : c₁ < W) (hr₂ : r₂ < B) (hc₂ : c₂ < W) :
    sourceRow W r₁ c₁ < B * W ∧
    (sourceRow W r₁ c₁ = sourceRow W r₂ c₂ ↔ r₁ = r₂ ∧ c₁ = c₂) := by
  unfold sourceRow
  constructor
  · have hmul : (r₁ + 1) * W ≤ B * W := Nat.mul_le_mul_right W (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  · constructor
    · intro heq
      have hdiv : (r₁ * W + c₁) / W = r₁ := by
        rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left c₁ r₁ (by omega),
          Nat.div_eq_of_lt hc₁, Nat.zero_add]
      have hdiv2 : (r₂ * W + c₂) / W = r₂ := by
        rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left c₂ r₂ (by omega),
          Nat.div_eq_of_lt hc₂, Nat.zero_add]
      have hr : r₁ = r₂ := by rw [← hdiv, heq, hdiv2]
      subst hr
      exact ⟨rfl, by omega⟩
    · rintro ⟨rfl, rfl⟩; rfl

/-! ### Part 5: Shortened-Boundary Bonus Draw & Empty-Interval No-Commit Invariants -/

/-- Packed verification mask: `live ∧ (local + 1 < widths[owner])`. -/
def verifyMask (counts : List Nat) (t : Nat) : Bool :=
  packedLive counts t && decide (packedLocal counts t + 1 < counts.getD (packedOwner counts t) 0)

/-- Shortened-boundary target-only bonus draw invariant: at the last packed row
`t = indptr[r] + (counts[r] - 1)` of any non-empty request `r` (including
shortened intervals `0 < counts[r] < W`), `verifyMask` is `false`, forcing a
target-only bonus draw instead of verifying draft column `counts[r]`. -/
theorem shortened_boundary_target_only {counts : List Nat} {r w : Nat}
    (hr : counts[r]? = some w) (hpos : 0 < w) :
    let t := packRow counts r (w - 1)
    packedLive counts t = true ∧
    packedOwner counts t = r ∧
    packedLocal counts t = w - 1 ∧
    verifyMask counts t = false := by
  have hb := (packed_row_coordinates_bijection counts).2 r (w - 1) w hr (by omega)
  obtain ⟨htot, hown, hloc, hlive⟩ := hb
  refine ⟨hlive, hown, hloc, ?_⟩
  unfold verifyMask
  rw [hlive, hown, hloc]
  have hget : counts.getD r 0 = w := by simp [List.getD, hr]
  rw [hget]
  simp [show ¬(w - 1 + 1 < w) by omega]

/-- First failing column in `0 .. W-1` (`min` over columns where `passed c = false`). -/
def firstFailure (W : Nat) (passed : Nat → Bool) : Nat :=
  (List.range W).foldr (fun c acc => min (if passed c then W else c) acc) W

theorem firstFailure_le_of_false {W c : Nat} {passed : Nat → Bool}
    (hc : c < W) (hfalse : passed c = false) :
    firstFailure W passed ≤ c := by
  unfold firstFailure
  suffices ∀ (xs : List Nat), c ∈ xs →
      xs.foldr (fun j acc => min (if passed j then W else j) acc) W ≤ c by
    exact this (List.range W) (List.mem_range.mpr hc)
  intro xs hmem
  induction xs with
  | nil => simp at hmem
  | cons x xs ih =>
    rw [List.foldr_cons]
    rcases List.mem_cons.mp hmem with rfl | htail
    · simp only [hfalse, Bool.false_eq_true, ite_false]
      exact Nat.min_le_left _ _
    · exact (Nat.min_le_right _ _).trans (ih htail)

/-- Committed length for a packed request of verified width `width ≤ W`. -/
def committedLength (W width : Nat) (accepted : Nat → Bool) : Nat :=
  if width = 0 then 0
  else firstFailure W (fun c => accepted c && decide (c + 1 < width)) + 1

/-- Committed length of every non-empty packed request `0 < width ≤ W` always
lies in `[1, width]`, never exceeding the verified prefix. -/
theorem committedLength_within_prefix {W width : Nat} (accepted : Nat → Bool)
    (hpos : 0 < width) (hle : width ≤ W) :
    1 ≤ committedLength W width accepted ∧ committedLength W width accepted ≤ width := by
  unfold committedLength
  have hne : width ≠ 0 := by omega
  simp only [hne, ite_false]
  have hfalse : (accepted (width - 1) && decide (width - 1 + 1 < width)) = false := by
    simp [show ¬(width - 1 + 1 < width) by omega]
  have hff := firstFailure_le_of_false (W := W) (c := width - 1)
    (passed := fun c => accepted c && decide (c + 1 < width)) (by omega) hfalse
  omega

/-- Clamped accepted row count and last-row index for a CSR verify slice. -/
def acceptedVerifyCount (accepted : Int) (width : Nat) : Nat :=
  min (Int.toNat accepted) width

def acceptedVerifyLastRow (start : Nat) (accepted : Int) (width : Nat) : Int :=
  let c := acceptedVerifyCount accepted width
  if c > 0 then (start + c - 1 : Nat) else -1

/-- Empty-interval no-commit invariant (`counts[r] = 0`): no live packed row is
owned by `r`, committed length is `0`, no column is emitted, and the accepted
row slice yields `count = 0` and `lastRow = -1`. -/
theorem empty_interval_no_commit {counts : List Nat} {r W : Nat}
    (hr : counts[r]? = some 0) (accepted : Nat → Bool) (accLen : Int) :
    (∀ t < counts.sum, packedOwner counts t ≠ r) ∧
    committedLength W 0 accepted = 0 ∧
    (∀ c < W, ¬(c < committedLength W 0 accepted)) ∧
    acceptedVerifyCount accLen 0 = 0 ∧
    acceptedVerifyLastRow (csrStart counts r) accLen 0 = -1 := by
  refine ⟨?_, rfl, fun _ _ h => Nat.not_lt_zero _ h, by simp [acceptedVerifyCount],
    by simp [acceptedVerifyLastRow, acceptedVerifyCount]⟩
  intro t ht heq
  obtain ⟨w, hw, hc, _, _⟩ := (packed_row_coordinates_bijection counts).1 t ht
  rw [heq] at hw
  have : w = 0 := Option.some.inj (hw.symm.trans hr)
  omega

/-- Exact contrast between sequential FP32 accumulation stalling and exact
31-bit integer prefix accumulation: `0.25 + 2^(-27)` rounds back to `0.25`
(`0x3E800000`) under IEEE-754 binary32 RNE because `2^(-27) < 0.5 * ULP(0.25)`,
whereas in 31-bit fixed-point units `2^(-27)` has exact positive integer weight
`16` (`1024 * 16 = 16384` with zero absorption). -/
theorem fp32_seq_stall_vs_int_exact :
    IsRNE 0x3E800000 ((1 : ℝ) / 4 + (1 : ℝ) / 2 ^ 27) ∧
    Sampling.Quantization.units (2 ^ 122) = 16 ∧
    1024 * Sampling.Quantization.units (2 ^ 122) = 16384 := by
  have hrne : IsRNE 0x3E800000 ((1 : ℝ) / 4 + (1 : ℝ) / 2 ^ 27) := by
    apply IsRNE.of_open_midpoints (by decide) (by decide)
    · unfold f32Val; norm_num
    · unfold f32Val; norm_num
  have hu : Sampling.Quantization.units (2 ^ 122) = 16 := by
    unfold Sampling.Quantization.units
    decide
  exact ⟨hrne, hu, by rw [hu]⟩

#print axioms f32Units_is_Binary32Unit
#print axioms fp32_seq_stall_vs_int_exact
#print axioms f32Val_eq_val_units
#print axioms f32Val_strictMono
#print axioms IsRNE.unique
#print axioms IsRNE.mono
#print axioms IsRNE.mul_le_left
#print axioms survival_monotone
#print axioms sortKey_row_strict_desc
#print axioms selected_prefix_downward_closed
#print axioms nonfinite_dominates_finite
#print axioms exp_neg2_rne
#print axioms exp_neg1_rne
#print axioms exp_pos2_rne
#print axioms sig_2_rne
#print axioms sig_1_rne
#print axioms sig_neg2_rne
#print axioms sequential_vs_wider_one_ulp
#print axioms sequential_fp32_tie_break_separation
#print axioms packed_row_coordinates_bijection
#print axioms sourceRow_injective_and_bounded
#print axioms shortened_boundary_target_only
#print axioms committedLength_within_prefix
#print axioms empty_interval_no_commit
end Sampling.VerifyLayout
end
