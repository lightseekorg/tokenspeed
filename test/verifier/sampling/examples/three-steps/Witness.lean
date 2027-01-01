import Check
open SamplingSearch
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def cfg : Domain := ⟨16, 2, 1, 2⟩
def weights : List Nat := [4, 16777215, 0, 3, 0, 7, 11, 0, 0, 126387, 3, 16650799, 0, 1, 1, 1]

theorem checked : claim cfg weights 8451817 10 11 3 = true := by
  decide +kernel

theorem counterexample : ∃ p u, legal cfg p u = true ∧ owns cfg p u 11 = true ∧
    (Model.trace (row cfg p) u).id = 10 ∧ ¬ owns cfg p u 10 = true ∧
    gap cfg p u 10 = 3 ∧ cfg.budget < 3 := witness checked

theorem path_checked : let t := Model.trace (row cfg weights) 8451817;
    t.block = 5 ∧ t.lost = false ∧ t.fallback = false ∧
    (t.residual == 0) = false := by decide +kernel

#print axioms counterexample
#print axioms path_checked
