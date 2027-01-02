import Windows

/- A projection of decoded PTX. It accepts only unguarded integer ALU
   operations with deterministic semantics, 32-bit shared reads with explicit
   address, and a final positive-guarded back edge. Reads are supplied, not
   justified by a memory-order argument. The output is (registers, branch).
   There is no execution of an unsupported instruction. -/
namespace TS856
open Lachesis Lachesis.Front
set_option maxRecDepth 20000
set_option maxHeartbeats 10000000

abbrev Bank := Reg → Nat
def put (a : Bank) (i v : Nat) : Bank := fun j => if j = i then v else a j

def readArg (a : Bank) : Src Reg → Option Nat
  | .reg i => some (a i)
  | .imm n => some n
  | _ => none

abbrev Outcome := Bank × Option (Nat × Nat)

def project (mem : Memory) : List Op → Bank → Option Outcome
  | [], a => some (a,none)
  | [(some (p,true), .bra pc)], a => some (a,some (pc,a p))
  | (none,.alu o d srcs) :: more, a => do
    let xs ← srcs.mapM (readArg a)
    guard (xs.length = o.arity)
    match o.unspec xs with
    | some _ => none
    | none => project mem more (put a d (o.apply xs))
  | (none,.ld .weak (.sp .shared) 4 [d] (.disp reg 32 k)) :: more, a =>
    project mem more (put a d (mem (ofInt 32 ((a reg : Int) + k))))
  | _, _ => none

theorem deterministic (o : AluOp) (xs : List Nat) (h : o.unspec xs = none) (v : Nat) :
    o.gives xs v = true ↔ v = o.apply xs := by
  simp [AluOp.gives,h]

def getLoop (code : List Op) (pc lo hi dr : Nat) (arbitrary : Bank)
    (mem : Memory) (base r l h : Nat) : Option (Nat × Nat × Nat) := do
  let a := put (put (put (put arbitrary 13 base) lo l) hi h) dr r
  let (b,some (dest,flag)) ← project mem code a | none
  guard (pc = dest)
  return (b lo, b hi, flag)

def getResult (code : List Op) (mem : Memory) (a : Bank) (dst : Reg) : Option Nat := do
  let (b,none) ← project mem code a | none
  return b dst

theorem outer_projection (a : Bank) (mem : Memory) (base r l h : Nat) :
    getLoop outerCode 5797 5469 5468 5470 a mem base r l h =
    some (round false mem base r l h) := by rfl

theorem inner_projection (a : Bank) (mem : Memory) (base r l h : Nat) :
    getLoop innerCode 5890 5563 5562 5490 a mem base r l h =
    some (round true mem base r l h) := by rfl

theorem rest_projection (a : Bank) (mem : Memory) (base r g : Nat) :
    getResult restCode mem (put (put (put a 13 base) 5467 r) 5469 g) 5490 =
    some (alu (.sub 64) [r, mem (address base g)]) := by rfl

theorem col_projection (a : Bank) (mem : Memory) (g j : Nat) :
    getResult colCode mem (put (put a 5469 g) 16 j) 5492 = some (slotColumn g j) := by rfl

theorem join_projection (a : Bank) (mem : Memory) (g j : Nat) :
    getResult joinIDCode mem (put (put a 5469 g) 5563 j) 11 = some (finalID g j) := by rfl

#print axioms outer_projection
#print axioms inner_projection
#print axioms rest_projection
#print axioms join_projection
end TS856
