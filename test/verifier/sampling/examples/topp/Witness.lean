import Selection
open Selection
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000

def profile : Profile := .topP 4
def values : List Nat := [8388611, 8388609, 8388607, 8388605]
theorem sensitivity : differs profile 12582914 values = true ∧
    masks profile 12582914 values = ([true, true, true, true], [true, true, true, false]) := by decide +kernel
#print axioms sensitivity
