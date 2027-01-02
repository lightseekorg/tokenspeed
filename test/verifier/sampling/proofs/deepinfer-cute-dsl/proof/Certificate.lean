import Store
import Negative
namespace TS856
open Lachesis Lachesis.Front TwoLevel FixedSelection

-- The statement is about windows projected from the full decoded program.
-- The two Reads assumptions and the supplied bounded draw are explicit.
theorem selected_windows (a : Bank) (gs : Groups) (outer : Memory) (inner : Nat → Memory)
    (base r : Nat) (h : Inputs gs outer inner base r) :
    ∃ d, decodeKernelText raw = .ok d ∧
       choose d a outer inner base r = token 2048 (draw gs r) ∧
       (∃ id < 163840, choose d a outer inner base r = some id) ∧
       window d 5911 6 = tailCode := by
  obtain ⟨answer,range⟩ := actual _ raw.decoded a gs outer inner base r h
  exact ⟨raw.program,raw.decoded,answer,range,tail_raw⟩

theorem both_texts (a : Bank) (gs : Groups) (outer : Memory) (inner : Nat → Memory)
    (base r : Nat) (h : Inputs gs outer inner base r) :
    choose raw.program a outer inner base r = choose rounded.program a outer inner base r := by
  rw [(refine matches_raw a h).1,(refine matches_rounded a h).1]
#print axioms selected_windows
#print axioms sound
#print axioms both_texts
#print axioms wrong_on_equality
#print axioms raw_obstruction
#print axioms verify_obstruction
#print axioms ordinary_body
#print axioms verify_body
#print axioms writer
#print axioms store_step
end TS856
