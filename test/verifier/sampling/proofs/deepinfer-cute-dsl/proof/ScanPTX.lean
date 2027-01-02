import ScanVector
import ScanPublish

namespace TS856.Scan
open Lachesis Lachesis.Front TwoLevel
set_option maxHeartbeats 8000000
set_option maxRecDepth 140000

-- Four register programs run in two phases. Predicate setup can precede
-- a CTA barrier. There is no write to those predicates in the omitted
-- address/load fragment, whose input and output are checked separately.
def emptyV : VBank := fun _ _ => 0
def runWarp (d : KDecoded) (inner combine : Bool) (v : Vec) : Option Vec :=
  match inner,combine with
  | false,false => output (window d 5578 20) (seedWarp emptyV 5252 v) 5279
  | false,true => output (window d 5604 5 ++ window d 5614 15) (seedWarp emptyV 5291 v) 5311
  | true,false => output (window d 5831 6 ++ window d 5837 15) (seedWarp emptyV 5494 v) 5525
  | true,true => output (window d 5857 6 ++ window d 5865 15) (seedWarp emptyV 5534 v) 5554

theorem warp_project {d : KDecoded} (h : Pinned d) (inner combine : Bool) (v : Vec) :
    runWarp d inner combine v = some (five v) := by
  obtain ⟨a,b,c,e⟩ := four_warps emptyV v
  cases inner <;> cases combine <;>
    simp only [runWarp,h.upA_eq,h.upB_eq,h.upC_eq,h.upD_eq,h.predB_eq,h.predC_eq,h.predD_eq]
  · exact a
  · exact b
  · exact c
  · exact e

def finishWith (aCode cCode : List TS856.Op) (inner total : Bool) (w : Nat) (u v : Vec) : Option Vec :=
  let a := setV emptyV 5254 (fun _ => w)
  if inner then
    output cCode
      (setV (setV (setV a 5313 (fun _ => predLane w)) 5525 u) 5554 v)
      (if total then 5559 else 5558)
  else
    output aCode (setV (setV a 5279 u) 5311 v)
      (if total then 5319 else 5318)

def finish (d : KDecoded) := finishWith (window d 5629 7)
    (window d 5857 6 ++ window d 5880 4)

def join (w : Nat) (u v : Vec) : Vec := fun j =>
  plus (alu .selp [0,v (shflSrc .idx j (predLane w) 31).1,zeroWarp w]) (u j)

def finalTotal (v : Vec) : Vec := fun j => v (shflSrc .idx j 7 31).1

theorem finish_project {d : KDecoded} (h : Pinned d) (inner : Bool)
    (w : Nat) (u v : Vec) :
    finish d inner false w u v = some (join w u v) ∧
    finish d inner true w u v = some (finalTotal v) := by
  unfold finish
  rw [h.sumA_eq,h.predD_eq,h.sumC_eq]
  cases inner <;> simp [finishWith, output, regs, regStep, setV, readV,
      sumA,predD,sumC,plus,alu,predLane]
  all_goals exact ⟨rfl,rfl⟩
-- An unrecognized instruction gives none. Every invocation below has
-- been proved to return some before the data is passed on.
def firstStage (d : KDecoded) (inner : Bool) (v : Vec) (w : Nat) :=
  (runWarp d inner false (warpInput v w)).getD (fun _ => 2^32)
def scratchStage (d : KDecoded) (inner : Bool) (v : Vec) :=
  fun j => firstStage d inner v (j%8) 31

def pipeline (d : KDecoded) (inner total : Bool) (v : Vec) (w : Nat) : Option Vec := do
  let u ← runWarp d inner false (warpInput v w)
  let b ← runWarp d inner true (scratchStage d inner v)
  finish d inner total w u b

theorem scratch_project {d : KDecoded} (h : Pinned d) (inner : Bool) (v : Vec) :
    scratchStage d inner v = secondInput v := by
  funext j
  unfold scratchStage firstStage
  rw [warp_project h, Option.getD_some, five_ok _ _ (by decide)]
  rfl

theorem ptx_prefix {d : KDecoded} (h : Pinned d) (inner : Bool) (v : Vec)
    (t : Nat) (ht : t < 256) :
    (pipeline d inner false v (t/32)).map (fun f => f (t%32)) = some (cta v t) := by
  have a := geometry ⟨t,ht⟩
  change laneWord t = t%32 ∧ warpWord t = t/32 ∧ _ at a
  have pl : predLane (t/32) = (t/32)-1 := by
    exact (congrArg predLane a.2.1.symm).trans a.2.2.2.2.1
  have valid : (shflSrc .idx (t%32) (predLane (t/32)) 31).1 < 32 := by
    rw [pl,idx_source ⟨t%32,by omega⟩ ⟨t/32-1,by omega⟩]
    omega
  simp only [pipeline, scratch_project h,warp_project h,Option.bind_eq_bind,Option.bind_some,
    (finish_project h inner _ _ _).1, Option.map_some, join]
  rw [five_ok _ _ valid, five_ok _ (t%32) (by omega)]
  rfl

theorem ptx_total {d : KDecoded} (h : Pinned d) (inner : Bool) (v : Vec)
    (w j : Nat) (hj : j < 32) :
    (pipeline d inner true v w).map (fun f => f j) = some (mass v j) := by
  simp only [pipeline,scratch_project h,warp_project h,Option.bind_eq_bind,Option.bind_some,
    (finish_project h inner _ _ _).2, Option.map_some, finalTotal]
  rw [five_ok _ _ (by rw [idx_source ⟨j,hj⟩ ⟨7,by decide⟩];decide)]
  rfl

#print axioms ptx_prefix
#print axioms ptx_total
end TS856.Scan
