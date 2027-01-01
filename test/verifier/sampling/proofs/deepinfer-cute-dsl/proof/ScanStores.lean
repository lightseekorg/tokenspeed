import ScanWindows
import ScanPublish
namespace TS856.Scan
open Lachesis Lachesis.Front TwoLevel
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

-- Register and per-element shared-store projection. The displacement is
-- evaluated as a Nat, with address range justified by the address lemmas.
abbrev Burst := Nat × List Nat
def sends : List TS856.Op → Bank → Option (List Burst)
  | [], _ => some []
  | (none,.bar (.imm 0) (.imm 0) .sync) :: rest,a => sends rest a
  | (none,.alu o d args) :: rest, a => do
    let vs ← args.mapM (readArg a)
    guard (vs.length = o.arity)
    match o.unspec vs with
    | some _ => none
    | none => sends rest (put a d (o.apply vs))
  | (none,.st .weak (.sp .shared) 4 (.disp r 32 off) args) :: rest, a => do
    guard (0 ≤ off)
    let vs ← args.mapM (readArg a)
    let xs ← sends rest a
    return (a r + off.toNat, vs) :: xs
  | (some (p,true),.bra _) :: rest, a =>
    -- In these three pinned fragments the taken path skips all remaining
    -- stores and rejoins at the end or at the final barrier.
    if a p = 0 then sends rest a else some []
  | _, _ => none

def start (v : Vec) (t : Nat) (r : Reg) : Nat :=
  match r with
  | 5058 => v (8*t)
  | 5084 => v (8*t+1)
  | 5110 => v (8*t+2)
  | 5136 => v (8*t+3)
  | 5163 => v (8*t+4)
  | 5189 => v (8*t+5)
  | 5215 => v (8*t+6)
  | 5241 => v (8*t+7)
  | _ => 0

def rootRegs (base t : Nat) : Bank := put (put (fun _ => 0) 13 base) 16 t
def dataRegs (v : Vec) (base t endWord : Nat) :=
  put (put (put (start v t) 750 (plus base (groupBase t))) 5252 (chunk v t)) 5318 endWord

theorem pack_ok (v : Vec) (t : Nat) :
    getResult (window raw.program 5569 7) (fun _ => 0) (start v t) 5252 = some (chunk v t) := by
  rw [pinned.pack_eq];rfl

theorem address_programs (base t : Nat) :
    let a := rootRegs base t
    let get := fun code reg => getResult code (fun _ => 0) a reg
    get (window raw.program 36 1 ++ window raw.program 734 2) 750 = some (plus base (groupBase t)) ∧
    get (window raw.program 38 2) 42 = some (plus base (slotBase t)) ∧
    get (window raw.program 5576 2) 5253 = some (laneWord t) ∧
    get (window raw.program 5576 2) 5254 = some (warpWord t) ∧
    get ((window raw.program 5609 5).drop 1 |>.take 3) 5290 = some (plus base (readOffset t)) := by
  rw [pinned.offset8_eq,pinned.offset32_eq,pinned.offset4_eq,pinned.lanes_eq,pinned.exchangeA_eq]
  exact ⟨rfl,rfl,rfl,rfl,rfl⟩

theorem zero_write (base t : Nat) :
    sends (window raw.program 5636 3) (rootRegs base t) =
    if skipZero t = 0 then some [(base+32,[0])] else some [] := by
  rw [pinned.lead_eq]
  rfl

theorem scratch_writes (base t value : Nat) :
    let regs := put (put (rootRegs base t) 5253 (laneWord t)) 5254 (warpWord t)
    let result := if skipWrite (laneWord t) = 0 then
      some [(plus base (writeOffset (warpWord t)),[value])] else some []
    sends (window raw.program 5598 6) (put regs 5279 value) = result ∧
    sends (window raw.program 5831 6 ++ window raw.program 5852 5) (put regs 5525 value) = result := by
  rw [pinned.sendA_eq,pinned.predC_eq,pinned.sendC_eq]
  exact ⟨rfl,rfl⟩

def packedStores (v : Vec) (base t : Nat) : List Burst :=
  let a := plus base (groupBase t)
  [(a+36,[written v t 0]),(a+40,[written v t 1,written v t 2]),
   (a+48,[written v t 3,written v t 4,written v t 5,written v t 6]),(a+64,[written v t 7])]

theorem group_writes (base t : Nat) (v : Vec) :
    sends (window raw.program 5639 13) (dataRegs v base t (cta (chunk v) t)) =
      some (packedStores v base t) := by
  rw [pinned.outA_eq];rfl

theorem slot_writes (base t value : Nat) :
    sends (window raw.program 5884 4)
      (put (put (rootRegs base t) 42 (plus base (slotBase t))) 5558 value) =
    if skipSlot t = 0 then some [(plus base (slotBase t)+36,[value])] else some [] := by
  rw [pinned.outC_eq];rfl

def flatten (stores : List Burst) : List (Nat × Nat) :=
  stores.flatMap fun (addr,vs) => vs.zipIdx.map fun (v,i) => (addr + 4*i,v)

theorem field (v : Vec) (base t j : Nat) (hj : j<8) :
    (flatten (packedStores v base t))[j]? =
    some (plus base (groupBase t)+storeDelta j, written v t j) := by
  have cases : j=0 ∨ j=1 ∨ j=2 ∨ j=3 ∨ j=4 ∨ j=5 ∨ j=6 ∨ j=7 := by omega
  rcases cases with h|h|h|h|h|h|h|h <;> subst j <;> rfl

#print axioms pack_ok
#print axioms scratch_writes
#print axioms group_writes
#print axioms slot_writes
#print axioms field
end TS856.Scan
