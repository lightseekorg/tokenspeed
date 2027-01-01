import ScanVector
import BadScanText
namespace TS856.Scan
open Lachesis Lachesis.Front
set_option maxHeartbeats 20000000
set_option maxRecDepth 100000

def damaged := upA.set 12
  (none,Instr.shfl .up 5270 5271 (.reg 5269) (.imm 4) (.imm 0) (.imm 4294967295))

theorem mutant_bound : window altered.program 5578 20 = damaged := by
  rw [windows_of altered.line altered.body _ _ (by decide)]
  rfl

-- A lane's eight groups carry one unit altogether. The first four
-- threads should not be counted a second time by lane 8.
def inspectLane (code : List TS856.Op) (j : Nat) :=
  (output code (seedWarp (fun _ _ => 0) 5252 (fun _ => 1)) 5279).map (fun x => x j)

theorem difference :
    inspectLane (window raw.program 5578 20) 8 = some 9 ∧
    inspectLane (window altered.program 5578 20) 8 = some 13 ∧
    inspectLane (window raw.program 5578 20) 31 = some 32 ∧
    inspectLane (window altered.program 5578 20) 31 = some 32 := by
  rw [pinned.upA_eq,mutant_bound]
  decide +kernel

theorem detected : ¬ Pinned altered.program := by
  intro h
  have v := difference
  rw [h.upA_eq, pinned.upA_eq] at v
  have := v.1.symm.trans v.2.1
  contradiction
#print axioms mutant_bound
#print axioms difference
#print axioms detected
end TS856.Scan
