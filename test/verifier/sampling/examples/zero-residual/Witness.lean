import Check
open SamplingSearch
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def cfg : Domain := ⟨16, 2, 1, 1⟩
def weights : List Nat := [0, 2, 12, 16777215, 0, 11, 0, 7, 2, 1, 150847, 0, 1, 4, 0, 16626330]

theorem checked : claim cfg weights 8464050 12 13 2 = true := by
  decide +kernel

theorem counterexample : ∃ p u, legal cfg p u = true ∧ owns cfg p u 13 = true ∧
    (Model.trace (row cfg p) u).id = 12 ∧ ¬ owns cfg p u 12 = true ∧
    gap cfg p u 12 = 2 ∧ cfg.budget < 2 := witness checked

theorem path_checked : let t := Model.trace (row cfg weights) 8464050;
    t.block = 6 ∧ t.lost = false ∧ t.fallback = false ∧
    (t.residual == 0) = true := by decide +kernel

#print axioms counterexample
#print axioms path_checked
