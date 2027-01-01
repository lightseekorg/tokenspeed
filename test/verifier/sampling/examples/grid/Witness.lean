import GridCover
set_option maxRecDepth 100000
set_option maxHeartbeats 32000000
def plan : Schedule.Plan := ⟨5,5,25,"fp32", "fp32", "fp32", "fp32", "tree", "linear", "scaled", "last_positive",1⟩
def weights : List Nat := [33554428, 1, 1, 2, 0]
theorem covered : Schedule.certified plan weights = true := by decide +kernel
theorem all_coins : ∀ k, 0 < k → k < Model.M →
    let i := (Schedule.simulate plan ⟨weights,k⟩).observed
    0 < weights[i]?.getD 0 ∧ SamplingSearch.gap (Schedule.planDomain plan) weights k i ≤ plan.budget :=
  Schedule.all_coins plan weights covered
#print axioms all_coins
