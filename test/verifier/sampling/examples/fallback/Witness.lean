import Check
open SamplingSearch
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def cfg : Domain := ⟨8, 4, 1, 1⟩
def weights : List Nat := [0, 0, 16759668, 17525, 16777215, 2, 21, 1]

theorem checked : claim cfg weights 16777214 7 6 2 = true := by
  decide +kernel

theorem counterexample : ∃ p u, legal cfg p u = true ∧ owns cfg p u 6 = true ∧
    (Model.trace (row cfg p) u).id = 7 ∧ ¬ owns cfg p u 7 = true ∧
    gap cfg p u 7 = 2 ∧ cfg.budget < 2 := witness checked

theorem path_checked : let t := Model.trace (row cfg weights) 16777214;
    t.block = 1 ∧ t.lost = true ∧ t.fallback = true ∧
    (t.residual == 0) = false := by decide +kernel

#print axioms counterexample
#print axioms path_checked
