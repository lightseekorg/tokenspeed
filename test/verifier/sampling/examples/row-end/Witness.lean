import Check
open SamplingSearch
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def cfg : Domain := ⟨8, 8, 1, 0⟩
def weights : List Nat := [8, 0, 16777207, 6, 0, 109177, 16668034, 0]

theorem violation : unsupported cfg weights 16777215 = true ∧
    rowEndChoice cfg weights 16777215 = 7 ∧ owns cfg weights 16777215 6 = true ∧
    (Model.trace (row cfg weights) 16777215).fallback = true ∧
    (Model.trace (row cfg weights) 16777215).id = 6 ∧
    0 < weights[6]?.getD 0 := by decide +kernel

theorem excluded : ∀ u, owns cfg weights u 7 = false :=
  empty_interval _ _ _ (by decide +kernel)
#print axioms violation
#print axioms excluded
