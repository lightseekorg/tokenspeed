import Refinement437.Quantization

/- A posteriori bounds for finite rows. All intermediate values are exact
   real interpretations of machine values. A nonfinite operation is outside
   this theorem. No error constant is assumed for a device transcendental. -/
noncomputable section
namespace Refinement437.ErrorBudget
open Finset Refinement437.Quantization
variable {n : ℕ}

def score (d inv c : ℝ) := Real.exp (d * inv + c)

-- The same finite offset c is used on both sides. It may include arbitrary
-- normalizer and re-normalizer error. Only within a fixed mask can it cancel.
theorem offset_cancels (x : Fin n → ℝ) (keep event : Finset (Fin n)) (β m c : ℝ) :
    (∑ i ∈ event ∩ keep, score (x i - m) β c) /
      (∑ i ∈ keep, score (x i - m) β c) =
    (∑ i ∈ event ∩ keep, Real.exp (x i * β)) / (∑ i ∈ keep, Real.exp (x i * β)) := by
  have h (i : Fin n) : score (x i - m) β c =
      Real.exp (x i * β) * Real.exp (c - m * β) := by
    rw [score, ← Real.exp_add]
    congr 1
    ring
  simp only [h, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos _).ne'

-- d = x - m, β = 1 / temperature. D, B and z are the computed
-- difference, reciprocal and multiply-add. The bounds permit subnormal
-- absolute errors. The rounded normalization offset c is shared by the row.
def drift (d B ed eb ef : ℝ) := ed * |B| + |d| * eb + ef

theorem score_drift (d β c D B z ed eb ef : ℝ)
    (sub : |D - d| ≤ ed) (inv : |B - β| ≤ eb) (fma : |z - (D * B + c)| ≤ ef) :
    |z - (d * β + c)| ≤ drift d B ed eb ef := by
  have h : z - (d * β + c) = (D - d) * B + d * (B - β) + (z - (D * B + c)) := by ring
  rw [h]
  apply (abs_add_le _ _).trans
  refine add_le_add ?_ fma
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_right sub (abs_nonneg _))
    (mul_le_mul_of_nonneg_left inv (abs_nonneg _))

theorem exp_drift {x z e : ℝ} (h : |z - x| ≤ e) :
    |Real.exp z - Real.exp x| ≤ Real.exp x * (Real.exp e - 1) := by
  have up : Real.exp z ≤ Real.exp x * Real.exp e := by
    rw [← Real.exp_add, Real.exp_le_exp]
    linarith [(abs_le.mp h).2]
  have dn : Real.exp x ≤ Real.exp z * Real.exp e := by
    rw [← Real.exp_add, Real.exp_le_exp]
    linarith [(abs_le.mp h).1]
  have ee : 0 ≤ Real.exp e - 1 := by
    have := Real.exp_le_exp.mpr ((abs_nonneg _).trans h)
    rw [Real.exp_zero] at this
    linarith
  apply abs_le.mpr
  constructor
  · by_cases ord : Real.exp z ≤ Real.exp x
    · nlinarith [mul_le_mul_of_nonneg_right ord ee]
    · linarith [mul_nonneg (Real.exp_pos x).le ee]
  · linarith

def scaled (p : ℝ) := w p / scale

-- The selected probability may round above one. Account for that excess
-- explicitly instead of silently assuming a normalized machine row.
theorem quant_loss (p : ℝ) (hp : 0 ≤ p) :
    0 ≤ scaled p ∧ |scaled p - p| ≤ 1 / scale + max (p - 1) 0 := by
  have sc : 0 < scale := by unfold scale; norm_num
  have h : w p = w (min p 1) := by
    rcases le_total p 1 with h | h
    · rw [min_eq_left h]
    rw [min_eq_right h]
    have hw (q : ℝ) (hq : 1 ≤ q) : w q = scale - 1 := by
      have hf := Nat.lt_floor_add_one (scale * q)
      exact min_eq_right (by nlinarith)
    rw [hw p h, hw 1 le_rfl]
  have ⟨h0, h1, h2⟩ := unit_loss (le_min hp zero_le_one) (min_le_right p 1)
  unfold scaled
  rw [h]
  have a : w (min p 1) / scale ≤ min p 1 := (div_le_iff₀ sc).mpr (by linarith)
  have b : min p 1 ≤ w (min p 1) / scale + 1 / scale := by
    rw [← add_div, le_div_iff₀ sc]
    linarith
  refine ⟨div_nonneg h0 sc.le, abs_le.mpr ?_⟩
  rcases le_total p 1 with l | l
  · rw [min_eq_left l] at a b ⊢
    constructor <;> linarith [le_max_right (p - 1) 0]
  · rw [min_eq_right l] at a b ⊢
    constructor <;> linarith [le_max_left (p - 1) 0]

def localBudget (d β c B p ed eb ef ex : ℝ) :=
  1 / scale + max (p - 1) 0 + (ex + score d β c * (Real.exp (drift d B ed eb ef) - 1))

theorem local_error (d β c D B z p ed eb ef ex : ℝ)
    (sub : |D - d| ≤ ed) (inv : |B - β| ≤ eb) (fma : |z - (D * B + c)| ≤ ef)
    (op : |p - Real.exp z| ≤ ex) (hp : 0 ≤ p) :
    |scaled p - score d β c| ≤ localBudget d β c B p ed eb ef ex := by
  have h := exp_drift (score_drift _ _ _ _ _ _ _ _ _ sub inv fma)
  exact (abs_sub_le _ p _).trans (add_le_add (quant_loss p hp).2
    ((abs_sub_le p (Real.exp z) _).trans (add_le_add op h)))

-- Allocate error only where needed. Different masks are explicit, so a
-- discontinuity of Top-P is never charged as an ulp of a probability.
def gate (b : Bool) (x : ℝ) : ℝ := if b then x else 0
def price (a b : Bool) (x v e : ℝ) :=
  if a then (if b then e else |x|) else (if b then |v| else 0)

theorem gate_error (a b : Bool) (x v e : ℝ) (same : a = true → b = true → |v - x| ≤ e) :
    |gate b v - gate a x| ≤ price a b x v e := by
  cases a <;> cases b <;> simp_all [gate, price]

-- Prefix and event bounds include the complement. This avoids an extra
-- factor of two after normalization.
theorem on_set (x v e : Fin n → ℝ) (ok : ∀ i, |v i - x i| ≤ e i)
    (s : Finset (Fin n)) :
    |(∑ i ∈ s, v i) - ∑ i ∈ s, x i| ≤ ∑ i ∈ s, e i := by
  rw [← sum_sub_distrib]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ok i)

theorem events (x v e : Fin n → ℝ) (ok : ∀ i, |v i - x i| ≤ e i)
    (hv : ∀ i, 0 ≤ v i) (small : ∑ i, e i < ∑ i, x i) :
    0 < ∑ i, v i ∧ ∀ s : Finset (Fin n),
      |(∑ i ∈ s, v i) / (∑ i, v i) - (∑ i ∈ s, x i) / (∑ i, x i)| ≤
        (∑ i, e i) / (∑ i, x i) := by
  have hn (i) : 0 ≤ e i := (abs_nonneg _).trans (ok i)
  have hx : 0 < ∑ i, x i := lt_of_le_of_lt (sum_nonneg fun i _ => hn i) small
  have h0 : 0 < ∑ i, v i := by linarith [(abs_le.mp (on_set x v e ok univ)).1]
  refine ⟨h0, fun s => ?_⟩
  let q := (∑ i ∈ s, v i) / (∑ i, v i)
  have hq0 : 0 ≤ q := div_nonneg (sum_nonneg fun i _ => hv i) h0.le
  have hq1 : q ≤ 1 := (div_le_one h0).mpr
    (sum_le_sum_of_subset_of_nonneg (subset_univ s) fun i _ _ => hv i)
  have eq : q * (∑ i, v i) = ∑ i ∈ s, v i := div_mul_cancel₀ _ h0.ne'
  have sub := subset_univ s
  have hA := abs_le.mp (on_set x v e ok s)
  have hB := abs_le.mp (on_set x v e ok (univ \ s))
  have sd (v : Fin n → ℝ) :
      (∑ i ∈ univ \ s, v i) = (∑ i, v i) - ∑ i ∈ s, v i :=
    eq_sub_iff_add_eq.mpr (Finset.sum_sdiff sub)
  rw [sd e, sd v, sd x] at hB
  have aux : |q * (∑ i, x i) - ∑ i ∈ s, x i| ≤ ∑ i, e i := by
    have hq := sub_nonneg.mpr hq1
    have he1 : 0 ≤ ∑ i ∈ s, e i := sum_nonneg fun i _ => hn i
    have he2 : 0 ≤ (∑ i, e i) - ∑ i ∈ s, e i :=
      sub_nonneg.mpr (sum_le_sum_of_subset_of_nonneg sub fun i _ _ => hn i)
    have a := mul_nonneg he1 hq0
    have b := mul_nonneg he2 hq
    apply abs_le.mpr
    constructor
    · linarith only [eq, a, b, mul_le_mul_of_nonneg_right hA.1 hq,
        mul_le_mul_of_nonneg_right hB.2 hq0]
    · linarith only [eq, a, b, mul_le_mul_of_nonneg_right hA.2 hq,
        mul_le_mul_of_nonneg_right hB.1 hq0]
  rw [show (∑ i ∈ s, v i) / (∑ i, v i) = q from rfl,
      ← mul_div_cancel_right₀ q hx.ne', ← sub_div, abs_div, abs_of_pos hx]
  exact div_le_div_of_nonneg_right aux hx.le

-- A row can have different exact and implemented supports, for instance
-- after a Top-P boundary changes. The local roundoff assumptions concern
-- only common support. Inputs outside it have an explicit mass cost.
structure Atom where
  ideal : Bool
  kept : Bool
  x : ℝ
  delta : ℝ
  z : ℝ
  p : ℝ
  ed : ℝ
  ef : ℝ
  ex : ℝ

def idealMass (m β c : ℝ) (a : Atom) := gate a.ideal (score (a.x - m) β c)
def machineMass (a : Atom) := gate a.kept (scaled a.p)
def budget (m β c B eb : ℝ) (a : Atom) :=
  price a.ideal a.kept (score (a.x - m) β c) (scaled a.p)
    (localBudget (a.x - m) β c B a.p a.ed eb a.ef a.ex)

structure Valid (m c B : ℝ) (a : Atom) : Prop where
  prob : 0 ≤ a.p
  sub : a.ideal → a.kept → |a.delta - (a.x - m)| ≤ a.ed
  fma : a.ideal → a.kept → |a.z - (a.delta * B + c)| ≤ a.ef
  op : a.ideal → a.kept → |a.p - Real.exp a.z| ≤ a.ex

theorem row_bound (a : Fin n → Atom) (m β c B eb : ℝ)
    (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i)) :
    0 < ∑ i, machineMass (a i) ∧ ∀ s : Finset (Fin n),
      |(∑ i ∈ s, machineMass (a i)) / (∑ i, machineMass (a i)) -
       (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
      (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i)) := by
  apply events _ _ _ _ _ small
  · intro i
    apply gate_error
    intro both1 both2
    have h := valid i
    exact local_error _ _ _ _ _ _ _ _ _ _ _ (h.sub both1 both2) inv
      (h.fma both1 both2) (h.op both1 both2) h.prob
  · intro i
    unfold machineMass gate
    split
    · exact (quant_loss _ (valid i).prob).1
    · exact le_rfl

-- A deterministic Top-P budget interval is stable if both adjacent
-- cumulative masses have sufficient distance to the threshold.
theorem stable_crossing (l r p L R P dl dr dp : ℝ)
    (hl : |L - l| ≤ dl) (hr : |R - r| ≤ dr) (hp : |P - p| ≤ dp)
    (lo : l + dl < p - dp) (hi : p + dp ≤ r - dr) :
    L < P ∧ P ≤ R := by
  constructor <;> linarith [(abs_le.mp hl).2, (abs_le.mp hr).1,
    (abs_le.mp hp).1, (abs_le.mp hp).2]

#print axioms offset_cancels
#print axioms row_bound
#print axioms stable_crossing
end Refinement437.ErrorBudget
