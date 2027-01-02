import Selection
open Selection
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def profile : Profile := .topK 4 2
def values : List Nat := [4125585, 4186112, 4259840, 4205679]
theorem sensitivity : differs profile 2 values = true ∧
    masks profile 2 values = ([false, false, true, true], [false, true, true, false]) := by decide +kernel
#print axioms sensitivity
