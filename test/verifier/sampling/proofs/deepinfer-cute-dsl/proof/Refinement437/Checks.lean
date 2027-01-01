import Refinement437.SourceProof

namespace Refinement437.Checks
open Refinement437.SourceProof Refinement437.Extracted

-- A caller can satisfy every entrywise check but violate the row bound.
def bad := [2 ^ 148, 2 ^ 148, 2 ^ 148, 2 ^ 148]

theorem overflow : (bad.map cudaWeight).sum = 2 ^ 32 ∧
    (bad.map cudaWeight).foldr add32 0 = 0 ∧
    (bad.map npuWeight).sum = 2 ^ 32 := by decide +kernel

-- First positive weight. Half of that threshold has no integer interval.
theorem lowest :
    cudaWeight (2 ^ 117) = 0 ∧ cudaWeight (2 ^ 118) = 1 ∧
    npuWeight (2 ^ 117) = 0 ∧ npuWeight (2 ^ 118) = 1 := by decide +kernel

-- Both binary searches must move right on equality.
#guard gpu [1, 1] 1 2 0 2 == 1
#guard npu [1, 1] 1 1 0 1 == 1
#guard cudaSelect [[1, 0], [0, 1]] 1 == some 3
#guard npuSelect 1 [[1, 0], [0, 1]] 1 == some 3

#print axioms overflow
#print axioms lowest
end Refinement437.Checks
