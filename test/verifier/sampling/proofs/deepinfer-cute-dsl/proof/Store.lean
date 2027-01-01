import Selection
import Steps
import Rounding

namespace TS856
open Lachesis Lachesis.Front
set_option maxRecDepth 100000
set_option maxHeartbeats 5000000

def tailCode : List Op := [
  (none, .alu (.setp .ne 32 false) 5581 [.reg 16, .imm 0]),
  (some (5581,true), .bra 5916),
  (none, .alu (.mulWide 32 false) 5582 [.reg 15, .imm 4]),
  (none, .alu (.add 64) 5583 [.reg 10, .reg 5582]),
  (none, .st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]),
  (none, .exit)]

theorem tail_raw : window raw.program 5911 6 = tailCode := by
  rw [windows_of raw.line raw.body _ _ (by decide)]
  rfl

theorem tail_rounded : window rounded.program 5911 6 = tailCode := by
  unfold window
  rw [← ordinary_body]
  exact tail_raw

theorem wide4 (x : Nat) (hx : x < 2^32) :
    alu (.mulWide 32 false) [x,4] = x*4 := by
  change ofInt 64 ((x % 2^32 * (4 % 2^32) : Nat) : Int) = _
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt (by decide : 4 < 2^32)]
  unfold ofInt
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  omega

-- A direct symbolic evaluation of the final guard and store address.
def storePlan (tid row atOut id : Nat) : Option (Nat × Nat) :=
  let skip := alu (.setp .ne 32 false) [tid,0]
  if skip ≠ 0 then none else
    let off := alu (.mulWide 32 false) [row,4]
    let ptr := alu (.add 64) [atOut,off]
    some (ofInt 64 ((ptr : Int)+0), id % 2^32)

theorem writer (tid row atOut id : Nat) (thread : tid < 256) (index : row < 2^32)
    (room : atOut + row*4 + 4 ≤ 2^64) (token : id < 163840) :
    storePlan tid row atOut id = if tid = 0 then some (atOut + row*4,id) else none := by
  have flag : alu (.setp .ne 32 false) [tid,0] = if tid = 0 then 0 else 1 := by
    change (if Cmp.on .ne 32 false tid 0 then 1 else 0) = _
    simp only [Cmp.on, Cmp.test, Bool.false_eq_true, ite_false, Nat.mod_eq_of_lt
      (show tid < 2^32 by omega), Nat.zero_mod]
    by_cases z : tid = 0 <;> simp [z]
  have ptr : alu (.add 64) [atOut,row*4] = atOut+row*4 :=
    Nat.mod_eq_of_lt (by omega)
  unfold storePlan
  rw [flag]
  by_cases z : tid = 0
  · simp only [z, ite_true, ne_eq, not_true_eq_false, ite_false, wide4 row index, ptr,
      Nat.mod_eq_of_lt (show id < 2^32 by omega)]
    unfold ofInt
    rw [Int.emod_eq_of_lt (by omega) (by omega)]
    congr 1
  · simp [z]

-- The store instruction itself, not a substitute for a proof of reachability
-- or absence of conflicting writes by another CTA.
theorem store_step {L : Type} (env : Env Reg L) (s : TState Reg)
    (told : Told) (pick : Pick) (ptr id : Nat) (ls : List (List L))
    (hp : s.regs 5583 = some ptr) (hi : s.regs 11 = some id)
    (b : ptr < 2^64) (bound : id < 163840)
    (valid : env.elems (.sp .global) 4 1 ptr = some ls) :
    step env s told pick none (.st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]) =
      some (⟨[(ls.zip [id]).map fun (l,x) => .acc ⟨l,.write .weak x⟩],[]⟩,s.adv) := by
  have off : ofInt 64 ((ptr:Int)+0) = ptr := by
    unfold ofInt
    rw [Int.emod_eq_of_lt (by omega) (by omega)]
    omega
  have src : s.val env (.disp 5583 64 0) = some ptr := by
    rw [TState.val, hp]
    exact congrArg some off
  change Instr.step env s told pick (.st .weak (.sp .global) 4 (.disp 5583 64 0) [.reg 11]) = _
  rw [Instr.step]
  have vs : s.val env (.reg 11) = some id := hi
  simp only [src, List.length_cons,List.length_nil, Option.bind_eq_bind, Option.bind_some,
    valid, List.mapM_cons, vs, List.mapM_nil, Option.pure_def]
  have cut : id % 2^(8*4) = id := Nat.mod_eq_of_lt (by omega)
  cases ls with
  | nil => rfl
  | cons l ls =>
    simp only [List.zip_cons_cons, List.zip_nil_right, List.map_cons, List.map_nil, cut]
#print axioms tail_raw
#print axioms writer
#print axioms store_step
end TS856
