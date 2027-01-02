import Selection
open Selection
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def profile : Profile := .reject
def values : List Nat := [902113, 14433340]
theorem sensitivity : differs profile 1048610 values = true ∧
    masks profile 1048610 values = ([true, false], [false, true]) := by decide +kernel
#print axioms sensitivity
