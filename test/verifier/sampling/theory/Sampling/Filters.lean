module

public import Sampling.CDF

@[expose] public section
noncomputable section
namespace Sampling.Filters
open Finset

variable {n : ℕ}

/-- Inputs are finite logits. A separate predicate represents the hard mask. -/
def beats (x : Fin n → ℝ) (j i : Fin n) : Prop :=
  x i < x j ∨ (x i = x j ∧ j < i)

def prior (x : Fin n → ℝ) (ok : Fin n → Prop) (i : Fin n) : Finset (Fin n) := by
  classical
  exact univ.filter fun j => ok j ∧ beats x j i

def greedy (x : Fin n → ℝ) (ok : Fin n → Prop) (i : Fin n) : Prop :=
  ok i ∧ ∀ j, ok j → ¬ beats x j i

/-- k = 0 disables this filter. Tie-breaking uses the least original index. -/
def topK (x : Fin n → ℝ) (ok : Fin n → Prop) (k : ℕ) (i : Fin n) : Prop :=
  ok i ∧ (k = 0 ∨ (prior x ok i).card < k)

theorem topOne (x : Fin n → ℝ) (ok : Fin n → Prop) (i : Fin n) :
    topK x ok 1 i ↔ greedy x ok i := by
  classical
  simp [topK, greedy, prior, Finset.card_eq_zero, Finset.filter_eq_empty_iff]

def normalize (w : Fin n → ℝ) (i : Fin n) : ℝ := w i / ∑ j, w j

theorem normalized (w : Fin n → ℝ) (h : 0 < ∑ j, w j) :
    ∑ i, normalize w i = 1 := by
  unfold normalize
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ h.ne'

def maskWeights (x : Fin n → ℝ) (ok : Fin n → Prop) (temp : ℝ) (i : Fin n) : ℝ := by
  classical
  exact if ok i then Real.exp (x i / temp) else 0

def softmax (x : Fin n → ℝ) (ok : Fin n → Prop) (temp : ℝ) :=
  normalize (maskWeights x ok temp)

theorem weightSum (x : Fin n → ℝ) (ok : Fin n → Prop) (temp : ℝ) (live : ∃ i, ok i) :
    0 < ∑ i, maskWeights x ok temp i := by
  classical
  obtain ⟨i,hi⟩ := live
  apply Finset.sum_pos'
  · intro j _
    unfold maskWeights
    split <;> positivity
  · exact ⟨i,mem_univ i,by simp [maskWeights,hi,Real.exp_pos]⟩

theorem softmax_mass (x : Fin n → ℝ) (ok : Fin n → Prop) (temp : ℝ) (live : ∃ i, ok i) :
    ∑ i, softmax x ok temp i = 1 :=
  normalized _ (weightSum x ok temp live)

theorem softmax_support (x : Fin n → ℝ) (ok : Fin n → Prop) (temp : ℝ)
    (live : ∃ i, ok i) (i : Fin n) : 0 < softmax x ok temp i ↔ ok i := by
  classical
  by_cases h : ok i
  · exact iff_of_true (div_pos (by simp [maskWeights,h,Real.exp_pos]) (weightSum x ok temp live)) h
  · simp [softmax, normalize, maskWeights, h]

/-- Prefix mass on the ranked retained set, excluding the current token. -/
def leftMass (x : Fin n → ℝ) (ok : Fin n → Prop) (temp : ℝ) (i : Fin n) : ℝ :=
  ∑ j ∈ prior x ok i, softmax x ok temp j

/-- Inclusive crossing. The first survivor is always retained. -/
def topP (x : Fin n → ℝ) (ok : Fin n → Prop) (temp p : ℝ) (i : Fin n) : Prop :=
  ok i ∧ (greedy x ok i ∨ leftMass x ok temp i < p)

def minP (w : Fin n → ℝ) (m : ℝ) (i : Fin n) : Prop :=
  0 < w i ∧ ∀ j, m * w j ≤ w i

/-- Apply Top-K, normalize the surviving logits, apply Top-P, then Min-P.
    The caller supplies a positive temperature, p,m in [0,1] and a live mask.
    Greedy (temperature zero) is handled separately. -/
def filtered (x : Fin n → ℝ) (live : Fin n → Prop) (k : ℕ) (temp p m : ℝ) :=
  let ks := topK x live k
  let ps := topP x ks temp p
  let w := softmax x ps temp
  softmax x (fun i => ps i ∧ minP w m i) temp

theorem topP_mono {p q : ℝ} (hpq : p ≤ q)
    {x : Fin n → ℝ} {ok : Fin n → Prop} {t : ℝ} {i : Fin n}
    (kept : topP x ok t p i) : topP x ok t q i :=
  ⟨kept.1, kept.2.imp_right (fun h => lt_of_lt_of_le h hpq)⟩

/-- A strict cutoff is stable outside the two-sided error bracket. -/
theorem margin {a b p e : ℝ} (h : |a - b| ≤ e) (sep : e < |a - p|) :
    a < p ↔ b < p := by
  obtain ⟨h1,h2⟩ := abs_le.mp h
  rcases lt_abs.mp sep with l|l <;> constructor <;> intro h' <;> linarith

end Sampling.Filters
end
