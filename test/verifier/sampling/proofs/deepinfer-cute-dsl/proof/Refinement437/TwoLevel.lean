import Refinement437.FixedSelection
import TwoLevel

/- Re-export of TwoLevel in the Refinement437 namespace so Layer-1 PTX
   certificates and Layer-2 Mathlib proofs share definitionally identical
   `TwoLevel.Groups`, `TwoLevel.pref`, `TwoLevel.token`, and `TwoLevel.both_refine`. -/
namespace Refinement437.TwoLevel

export _root_.TwoLevel (
  pref prefix_mono Cut pick_cut cudaLoop cuda_inv cuda
  ascendGroup group_min ascendLoop ascend_inv ascendSlot
  Groups Search execute Correct cuda_ok outer_ok inner_ok
  refines both_refine token same_token
  half zeros groups2048 groups4096 zero_sum layout_witness withPlateau
)

#print axioms _root_.TwoLevel.both_refine
#print axioms _root_.TwoLevel.same_token
#print axioms _root_.TwoLevel.layout_witness
end Refinement437.TwoLevel
