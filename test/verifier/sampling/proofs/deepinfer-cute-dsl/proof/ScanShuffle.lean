import Proofs.Kit.Sync
import ScanVector
namespace TS856.Scan
open Lachesis Lachesis.Front
set_option maxHeartbeats 4000000

theorem full_mask : ∀ q : Fin 32, ((4294967295 : Nat) % 2^32).testBit q.val = true := by
  decide +kernel

-- The meetings for a single dynamic shuffle have one offer per lane.
-- Prog.Met, not a supplied value of the read, determines the input array.
section
variable {Th Cta Clu L R : Type}
    {host : HostProgram Clu L} {P : Prog Th Cta Clu L R host}
    {runs : Th → List (StepOut L)}
theorem delivered (hm : P.Met runs) {t : Th} {i k j : Nat} {l : L} {x : Offer} {ins : Offers}
    (meet : ownAt runs t i k j = some (.meet l x ins))
    (pc : Nat) (v : Vec)
    (all : ∀ q : Fin 32, ∃ t' i' k' j' y,
        ownAt runs t' i' k' j' = some (.meet l ⟨pc,v q.val⟩ y) ∧ (P.env t').lane = q) :
    ∀ q : Fin 32, ins q = some ⟨pc,v q.val⟩ :=
  fun q => (hm t i k j l x ins meet q _).mpr (all q)
end

-- The resulting destination register follows the specified source lane.
-- Every premise other than the offers concerns the executing thread.
theorem shfl_step {L : Type} (env : Env Reg L) (s : TState Reg) (told : Told)
    (pick : Pick) (md : ShflMode) (d pred : Nat) (x b c : Src Reg) (a m n : Nat)
    (v : Vec) (different : d ≠ pred)
    (hx : s.val env x = some a) (hb : s.val env b = some m)
    (hc : s.val env c = some n)
    (offers : ∀ q : Fin 32, told.ins q = some ⟨s.pc,v q.val⟩) :
    ∃ rec u, step env s told pick none
      (.shfl md d pred x b c (.imm 4294967295)) = some (rec,u) ∧
      u.regs d = some (v ((shflSrc md env.lane m n).1%32)) ∧
      u.pc = s.pc+1 ∧ u.meets = s.meets+1 := by
  have good : MeetOk s told.ins = true := by
    simp [MeetOk,Offers.all,offers]
  have mask := full_mask env.lane
  have sel : s.val env (.imm 4294967295) = some 4294967295 := rfl
  simp only [step,Guard.eval,Option.bind_eq_bind,Option.bind_some,ite_true]
  rw [Instr.step]
  simp only [hx,hb,hc,Option.bind_eq_bind,Option.bind_some,meetStep,Instr.mask,sel,
    mask,guard,ite_true,good,Bool.and_true,offers,Option.map_some,Option.pure_def]
  simp [TState.adv,TState.set,different]

#print axioms delivered
#print axioms shfl_step
end TS856.Scan
