import Binding
import RoundedText
import VerifyText
import VerifyRoundedText

namespace TS856
open Lachesis Lachesis.Front
set_option maxRecDepth 100000
set_option maxHeartbeats 50000000

theorem verify_unmarked : verifyRaw.program.warned.unfused = 588 := by rfl
theorem verify_obstruction (C : KLaunch → KDecoded → Prop) : ¬ KernelClaim verifyRaw C :=
  no_claim verifyRaw.decoded (by rw [verify_unmarked]; decide) C

theorem explicit_marks :
    rounded.program.warned.unfused = 0 ∧ rounded.program.warned.guardedUni = 0 ∧
    verifyRounded.program.warned.unfused = 0 ∧ verifyRounded.program.warned.guardedUni = 0 := by
  exact ⟨rfl,rfl,rfl,rfl⟩

-- Equal decoded bodies in Lachesis's *unfused* semantics. The warning
-- prevents this from being used as a guarantee about compiler fusion.
theorem ordinary_body : raw.program.body = rounded.program.body := by
  rw [raw.body, rounded.body]
  rfl

theorem verify_body : verifyRaw.program.body = verifyRounded.program.body := by
  rw [verifyRaw.body, verifyRounded.body]
  rfl

theorem matches_rounded : Matches rounded.program := by
  constructor
  all_goals rw [windows_of rounded.line rounded.body _ _ (by decide)]
  all_goals rfl
#print axioms verify_obstruction
#print axioms explicit_marks
#print axioms ordinary_body
#print axioms verify_body
#print axioms matches_rounded
end TS856
