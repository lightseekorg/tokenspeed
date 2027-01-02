import Selection
open Selection
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def profile : Profile := .minP 3 12582912
def values : List Nat := [6710883, 5033171, 5033162]
theorem sensitivity : differs profile 12582912 values = true ∧
    masks profile 12582912 values = ([true, true, false], [true, true, true]) := by decide +kernel
#print axioms sensitivity
