import RawText
import Project

namespace TS856
open Lachesis Lachesis.Front
set_option maxHeartbeats 40000000
set_option maxRecDepth 100000

def window (d : KDecoded) (start n : Nat) := (d.body.drop start).take n

structure Matches (d : KDecoded) : Prop where
  outer : window d 5797 19 = outerCode
  rest : window d 5816 4 = restCode
  slot : window d 5820 2 = colCode
  inner : window d 5890 19 = innerCode
  joinID : window d 5909 2 = joinIDCode

theorem windows_of {d : KDecoded} (line : Nat → Op)
    (body : d.body = (List.range 5918).map line)
    (i len : Nat) (h : i+len ≤ 5918) :
    window d i len = (List.range len).map (fun j => line (i+j)) := by
  unfold window
  rw [body]
  apply List.ext_getElem
  · simp; omega
  · intro j h1 h2
    simp

theorem matches_raw : Matches raw.program := by
  constructor
  all_goals rw [windows_of raw.line raw.body _ _ (by decide)]
  all_goals rfl

theorem no_claim {txt : String} {d : KDecoded}
    (hd : decodeKernelText txt = .ok d) (nonzero : d.warned.unfused ≠ 0)
    (C : KLaunch → KDecoded → Prop) : ¬ KernelClaim txt C := by
  rintro ⟨z, hz, ⟨h, _⟩, _⟩
  have he : z = d := Except.ok.inj (hz.symm.trans hd)
  exact nonzero (congrArg (fun a : KDecoded => a.warned.unfused) he.symm |>.trans h)

theorem raw_unmarked : raw.program.warned.unfused = 550 := by rfl
theorem raw_obstruction (C : KLaunch → KDecoded → Prop) : ¬ KernelClaim raw C :=
  no_claim raw.decoded (by rw [raw_unmarked]; decide) C

#print axioms matches_raw
#print axioms raw_obstruction
end TS856
