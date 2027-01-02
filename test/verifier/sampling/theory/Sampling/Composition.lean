module

public import Sampling.Packing

@[expose] public section
noncomputable section

/-! End-to-end composition for a single ordinary draw over a strided `G × S`
table. Parameterized over any weight conversion matching `units` on
`Binary32Unit` and any selector refining two-level `FixedSelection.draw`. -/
namespace Sampling.Composition
open Sampling.Quantization Sampling.EndToEnd Sampling.ErrorBudget Sampling.Packing Sampling.TwoLevel
variable {n : Nat}

def table (a : Fin n → Atom) (u : Fin n → Nat) (G S : Nat) (convert : Nat → Nat) :=
  place G S (rowWeights a u convert)

/-- Composes a strided table with two-level exclusive bisection (`cuda`) and
parallel-min/bounded-round selection (`ascendGroup` / `ascendSlot`) across any
two weight conversions agreeing with `units` on `Binary32Unit`. -/
theorem ordinary (a : Fin n → Atom) (u : Fin n → Nat)
    (conv₁ conv₂ : Nat → Nat)
    (hc₁ : ∀ x, Binary32Unit x → conv₁ x = units x)
    (hc₂ : ∀ x, Binary32Unit x → conv₂ x = units x)
    (G S levels : Nat) (pos : 0 < G) (space : n ≤ S * G) (depth : S ≤ 2 ^ levels)
    (enc : ∀ i, Binary32Unit (u i) ∧ (a i).p = val (u i))
    (m β c B eb : ℝ) (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2) :
    let tbl₁ := table a u G S conv₁
    let tbl₂ := table a u G S conv₂
    let Z := Sampling.Layout.total tbl₁
    let sel₁ := fun r => token G (execute cuda cuda tbl₁ r)
    let sel₂ := fun r => token G (execute ascendGroup (ascendSlot levels) tbl₂ r)
    0 < Z ∧ Z < 2 ^ 32 ∧ Sampling.Layout.total tbl₂ = Z ∧
    (∀ r < Z, sel₁ r = sel₂ r) ∧
    ∀ s : Finset (Fin n),
      chance sel₁ Z s = chance sel₂ Z s ∧
      |chance sel₁ Z s -
        (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
        (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i)) := by
  obtain ⟨e₁, ok₁, _⟩ := bind_weights a u conv₁ hc₁ enc pos space
  obtain ⟨e₂, _, _⟩ := bind_weights a u conv₂ hc₂ enc pos space
  have heq : rowWeights a u conv₁ = rowWeights a u conv₂ := e₁.trans e₂.symm
  have rounds := enough_rounds G S levels (rowWeights a u conv₁) depth
  have hlen : (place G S (rowWeights a u conv₁)).length = G := place_length G S _
  obtain ⟨low, high, law⟩ := end_to_end_two_level a m β c B eb inv valid small headroom
    (place G S (rowWeights a u conv₁)) levels ok₁ rounds
  dsimp only [table]
  rw [← heq]
  simp only [hlen] at law
  refine ⟨low, high, rfl, ?_, law⟩
  intro r hr
  obtain ⟨left, right⟩ := both_refine (place G S (rowWeights a u conv₁)) r levels hr rounds
  rw [left, right]

/-- Composes a strided table with an arbitrary verified selector `sel` whose
behavior on `[0, Z)` refines `token G (FixedSelection.draw tbl r)`. -/
theorem ordinary_of_selector (a : Fin n → Atom) (u : Fin n → Nat)
    (conv : Nat → Nat) (hc : ∀ x, Binary32Unit x → conv x = units x)
    (G S : Nat) (pos : 0 < G) (space : n ≤ S * G)
    (enc : ∀ i, Binary32Unit (u i) ∧ (a i).p = val (u i))
    (m β c B eb : ℝ) (inv : |B - β| ≤ eb) (valid : ∀ i, Valid m c B (a i))
    (small : ∑ i, budget m β c B eb (a i) < ∑ i, idealMass m β c (a i))
    (headroom : (∑ i, idealMass m β c (a i)) + ∑ i, budget m β c B eb (a i) < 2)
    (sel : Nat → Option Nat)
    (hspec : ∀ r < Sampling.Layout.total (table a u G S conv),
      sel r = token G (Sampling.FixedSelection.draw (table a u G S conv) r)) :
    let tbl := table a u G S conv
    let Z := Sampling.Layout.total tbl
    0 < Z ∧ Z < 2 ^ 32 ∧ ∀ s : Finset (Fin n),
      |chance sel Z s -
        (∑ i ∈ s, idealMass m β c (a i)) / (∑ i, idealMass m β c (a i))| ≤
        (∑ i, budget m β c B eb (a i)) / (∑ i, idealMass m β c (a i)) := by
  obtain ⟨_, ok, _⟩ := bind_weights a u conv hc enc pos space
  have hlen : (table a u G S conv).length = G := place_length G S _
  exact end_to_end a m β c B eb inv valid small headroom (table a u G S conv) ok sel
    (fun r hr => by rw [hlen]; exact hspec r hr)

/-- Triangle-inequality bound between two backends with distinct error budgets. -/
theorem two_backends {p g h eg eh : ℝ} (lg : |g - p| ≤ eg) (lh : |h - p| ≤ eh) :
    |g - h| ≤ eg + eh := by
  rw [← abs_sub_comm p h] at lh
  exact (abs_sub_le g p h).trans (add_le_add lg lh)

#print axioms ordinary
#print axioms ordinary_of_selector
#print axioms two_backends
end Sampling.Composition
end
end
