import Selection
import MutantText
namespace TS856
open Lachesis Lachesis.Front
set_option maxHeartbeats 35000000
set_option maxRecDepth 100000
def badWindow : List Op := outerCode.set 13
  (none, .alu (.setp .le 32 false) 5484 [.reg 5470,.reg 5483])
theorem actual_mutation : window bad.program 5797 19 = badWindow := by
  rw [windows_of bad.line bad.body _ _ (by decide)]
  rfl

-- Sole mass is at group 1024: prefix[1024] = 0; prefix[1025] = 2^31-1.
-- Addressing is shared base 0 plus 32 bytes plus four bytes per index.
def testMem : Memory := fun addr => if addr < 32 + 4 * 1025 then 0 else 2147483647
def boundary (code : List Op) :=
  runLoop code 5797 5469 5468 5470 (fun _ => 0) testMem 0 0 11 0 2048

theorem wrong_on_equality :
    boundary (window raw.program 5797 19) = some 1024 ∧
    boundary (window bad.program 5797 19) = some 0 := by
  rw [matches_raw.outer,actual_mutation]
  decide +kernel

theorem rejected_by_binding : ¬ Matches bad.program := by
  intro h
  have v := h.outer
  have y := wrong_on_equality
  rw [v, matches_raw.outer] at y
  have := y.1.symm.trans y.2
  contradiction
#print axioms actual_mutation
#print axioms wrong_on_equality
#print axioms rejected_by_binding
end TS856
