module

public import Sampling.CDF
public import Events

@[expose] public section

namespace Sampling.Events
open Finset _root_.Events
noncomputable section
variable {ι : Type} [Fintype ι]

/-- Mass of any observable event, represented by a Boolean predicate. -/
def mass (p : ι → ℝ) (event : ι → Bool) : ℝ :=
  ∑ i, if event i then p i else 0

theorem everyEvent (observed target : ι → ℝ)
    (law : ∀ i, observed i = target i) (event : ι → Bool) :
    mass observed event = mass target event := by
  simp only [mass, law]

def pairMass (joint : ι → ι → ℝ) (event : ι → ι → Bool) : ℝ :=
  ∑ i, ∑ j, if event i j then joint i j else 0

/-- A second draw whose conditional law is the prescribed law on every
    reachable history. No assumption on zero-probability histories. -/
theorem everyPair (p q first : ι → ℝ) (next joint : ι → ι → ℝ)
    (initial : ∀ i, first i = p i)
    (chain : ∀ i j, joint i j = first i * next i j)
    (fresh : ∀ i, first i ≠ 0 → ∀ j, next i j = q j) (event : ι → ι → Bool) :
    pairMass joint event = pairMass (fun i j => p i * q j) event := by
  have factored : ∀ i j, joint i j = p i * q j := by
    intro i j
    rw [chain, ← initial]
    by_cases h : first i = 0
    · simp [h]
    · rw [fresh i h j]
  simp only [pairMass, factored]

/-- Two observations on the same seed must agree in distribution with
    cross-seed observations if the positions are independent and the seeds
    are independent. This implication applies to arbitrary marginals. -/
theorem exchange (a b : ι → ℝ) (same cross : ι → ι → ℝ)
    (within : ∀ i j, same i j = a i * b j)
    (across : ∀ i j, cross i j = a i * b j)
    (event : ι → ι → Bool) :
    pairMass same event = pairMass cross event := by
  simp only [pairMass, within, across]

end

def score (d : Array Int) (event : Nat → Bool) : Int :=
  ∑ i ∈ Finset.range d.size, if event i then cell d i else 0

theorem maximizes (d : Array Int) (event : Nat → Bool) :
    score d event ≤ score d (pick d) := by
  unfold score
  apply Finset.sum_le_sum
  intro i _
  simp only [pick, decide_eq_true_eq]
  split_ifs <;> omega

/-- For normalized distributions, taking the complement exchanges the two
    signs. The same selection therefore attains the maximum absolute gap. -/
theorem absolute (d : Array Int) (balanced : (∑ i ∈ Finset.range d.size, cell d i) = 0)
    (event : Nat → Bool) : |score d event| ≤ score d (pick d) := by
  have h : score d event + score d (fun i => !(event i)) = 0 := by
    unfold score
    rw [← Finset.sum_add_distrib]
    refine Eq.trans ?_ balanced
    apply Finset.sum_congr rfl
    intro i _
    cases he : event i <;> simp [he]
  have h' := maximizes d (fun i => !(event i))
  exact abs_le.mpr ⟨by omega, maximizes d event⟩

#print axioms everyPair
#print axioms absolute
end Sampling.Events
end
