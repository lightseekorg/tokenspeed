import FixedSelection

/- Re-export of FixedSelection in the Refinement437 namespace so Layer-1 PTX
   certificates and Layer-2 Mathlib proofs share definitionally identical
   `FixedSelection.pick` and `FixedSelection.draw`. -/
namespace Refinement437.FixedSelection

export _root_.FixedSelection (pick exists_pick pick_iff draw supported token_interval)

#print axioms _root_.FixedSelection.supported
#print axioms _root_.FixedSelection.token_interval
end Refinement437.FixedSelection
