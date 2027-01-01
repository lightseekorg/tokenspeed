import ScanWindows
import ScanCTA
namespace TS856.Scan
open Lachesis Lachesis.Front
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000

-- Vector registers range over a single warp. Each shuffle obtains its
-- source from the preceding register snapshot, before either write.
abbrev VBank := Reg → Vec
def setV (a : VBank) (d : Reg) (v : Vec) : VBank := fun i => if i=d then v else a i
def readV (a : VBank) (j : Nat) : Src Reg → Nat
  | .imm n => n
  | .reg i => a i j
  | .shared n => n
  | .disp i w k => ofInt w ((a i j : Int)+k)

-- Only the read-only register projection is evaluated here. Full-mask
-- peer delivery and the phase at which scratch is visible are separate.
def regStep (a : VBank) : TS856.Op → Option VBank
  | (none,.alu op d xs) => some (setV a d (fun j => op.apply (xs.map (readV a j))))
  | (none,.shfl mode d pred (.reg x) b c (.imm 4294967295)) =>
    let src := fun j => shflSrc mode j (readV a j b) (readV a j c)
    let value := fun j => a x (src j).1
    let ok := fun j => if (src j).2 then 1 else 0
    some (setV (setV a d value) pred ok)
  | _ => none

def regs (code : List TS856.Op) (a : VBank) := code.foldlM regStep a
def output (code : List TS856.Op) (a : VBank) (reg : Nat) :=
  (regs code a).map fun b => b reg

def wordStage (d : Nat) (x : Vec) (j : Nat) :=
  let peer := shifted d x j
  if d=1 then
    plus (alu .selp [0,peer,alu (.setp .eq 32 false) [j,0]]) (x j)
  else
    plus (x j) (alu .selp [peer,0,alu (.setp .gt 32 false) [j,d-1]])

def five (v : Vec) :=
  wordStage 16 (wordStage 8 (wordStage 4 (wordStage 2 (wordStage 1 v))))

def seedWarp (bank : VBank) (id : Nat) (v : Vec) := setV (setV bank 5253 (fun j => j)) id v

-- These equalities check register operands, destination and lane guards
-- for every vector, not just a table of values at individual lanes.
theorem four_warps (a : VBank) (v : Vec) :
    output upA (seedWarp a 5252 v) 5279 = some (five v) ∧
    output (predB++upB) (seedWarp a 5291 v) 5311 = some (five v) ∧
    output (predC++upC) (seedWarp a 5494 v) 5525 = some (five v) ∧
    output (predD++upD) (seedWarp a 5534 v) 5554 = some (five v) := by
  exact ⟨rfl,rfl,rfl,rfl⟩

theorem lane_select : ∀ i : Fin 32,
    (alu (.setp .eq 32 false) [i.val,0] = if i.val=0 then 1 else 0) ∧
    ∀ k : Fin 5, alu (.setp .gt 32 false) [i.val,2^k.val-1] =
      if 2^k.val ≤ i.val then 1 else 0 := by decide +kernel

theorem word_ok (k : Nat) (bound : k < 5) (v : Vec) (j : Nat) (lane : j < 32) :
    wordStage (2^k) v j = stage (2^k) v j := by
  have c := lane_select ⟨j,lane⟩
  have a := c.1
  have b := c.2 ⟨k,bound⟩
  change alu (.setp .eq 32 false) [j,0] = if j=0 then 1 else 0 at a
  change alu (.setp .gt 32 false) [j,2^k-1] = if 2^k≤j then 1 else 0 at b
  unfold wordStage stage
  rw [a,b]
  split
  · rename_i hk
    rw [hk]
    by_cases e : j=0
    · rw [ite_eq_left e,ite_eq_right (by omega : ¬1≤j)]
      exact plus_comm _ _
    · rw [ite_eq_right e,ite_eq_left (by omega : 1≤j)]
      exact plus_comm _ _
  · split <;> rfl

theorem lower_lane (k j : Nat) (b : k < 5) :
    (shflSrc .up j (2^k) 0).1 ≤ j := by
  have h := Nat.pow_le_pow_right (by decide : 0<2) (show k ≤ 4 by omega)
  simp [shflSrc,Nat.mod_eq_of_lt (show 2^k < 32 by omega)]
  split <;> first | exact Nat.sub_le _ _ | exact le_rfl

def wordTree : Nat → Vec → Vec
  | 0, v => v
  | k+1, v => wordStage (2^k) (wordTree k v)

theorem word_tree (k : Nat) (v : Vec) (j : Nat) (lane : j < 32) (bound : k ≤ 5) :
    wordTree k v j = tree k v j := by
  induction k generalizing j with
  | zero => rfl
  | succ k ih =>
    rw [wordTree,tree,word_ok k (by omega) _ j lane]
    unfold stage shifted
    have src := lower_lane k j (by omega)
    rw [ih _ lane (by omega),ih _ (by omega) (by omega)]

theorem five_ok (v : Vec) (j : Nat) (lane : j < 32) :
    five v j = tree 5 v j := word_tree 5 v j lane le_rfl

#print axioms four_warps
#print axioms five_ok
end TS856.Scan
