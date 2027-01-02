import Refinement437.Packing

/- Final statement for a single ordinary draw. Fixed masks can come from
   any policy. To compare to a particular policy, instantiate 'ideal' from
   its specification and 'kept' from the two actual filter executions. -/
noncomputable section
namespace Refinement437.Composition
open Refinement437.EndToEnd Refinement437.SourceProof Refinement437.ErrorBudget
  Refinement437.Packing Refinement437.Extracted
variable {n : Nat}

def table (a : Fin n → Atom) (u : Fin n → Nat) (G S : Nat) (convert : Nat → Nat) :=
  place G S (rowWeights a u convert)

theorem ordinary (a : Fin n → Atom) (u : Fin n → Nat)
    (G S levels : Nat) (pos : 0 < G) (space : n ≤ S * G) (depth : S ≤ 2 ^ levels)
    (enc : ∀ i, Binary32Unit (u i) ∧ (a i).p = val (u i))
    (m β c B eb : ℝ) (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2) :
    let gpu := table a u G S cudaWeight
    let npu := table a u G S npuWeight
    let Z := Refinement437.Layout.total gpu
    0 < Z ∧ Z < 2 ^ 32 ∧ Refinement437.Layout.total npu = Z ∧
    (∀ r < Z, cudaSelect gpu r = npuSelect levels npu r) ∧
    ∀ s : Finset (Fin n),
      chance (cudaSelect gpu) Z s = chance (npuSelect levels npu) Z s ∧
      |chance (cudaSelect gpu) Z s -
        (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
        (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i)) := by
  obtain ⟨converts, ok, _⟩ := bind_weights a u enc pos space
  have rounds := enough_rounds G S levels (rowWeights a u cudaWeight) depth
  obtain ⟨low, high, law⟩ := end_to_end a m β c B eb inv valid small headroom _ levels ok rounds
  dsimp only [table]
  rw [← converts]
  refine ⟨low, high, rfl, ?_, law⟩
  intro r hr
  obtain ⟨left, right⟩ := selector_refinement _ _ _ hr rounds
  exact left.trans right.symm

-- Variable probability table and masks. Both bounds reveal why equal
-- draws cannot be promised when a tiny stage error crosses a threshold.
theorem two_backends {p g h eg eh : ℝ} (lg : |g - p| ≤ eg) (lh : |h - p| ≤ eh) :
    |g - h| ≤ eg + eh := by
  rw [← abs_sub_comm p h] at lh
  exact (abs_sub_le g p h).trans (add_le_add lg lh)

#print axioms ordinary
#print axioms two_backends
end Refinement437.Composition
