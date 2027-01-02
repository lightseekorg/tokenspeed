import Selection
open Selection
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def profile : Profile := .gumbel 2 10000000
def values : List Nat := [5305]
theorem sensitivity : differs profile 1 values = true ∧
    masks profile 1 values = ([false, true], [true, false]) := by decide +kernel
#print axioms sensitivity
