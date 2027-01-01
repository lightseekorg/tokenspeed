import ScanMath
namespace TS856.Scan
open Lachesis TwoLevel
set_option maxHeartbeats 5000000

def laneWord (t : Nat) := alu (.and 32) [t,31]
def warpWord (t : Nat) := alu (.shr 32 false) [t,5]
def readOffset (t : Nat) := alu (.and 32) [alu (.shl 32) [t,2],28]
def writeOffset (w : Nat) := alu (.shl 32) [w,2]
def predLane (w : Nat) := plus (alu (.max 32 false) [w,1]) 4294967295
def zeroWarp (w : Nat) := alu (.setp .eq 32 false) [w,0]
def skipWrite (j : Nat) := alu (.setp .ne 32 false) [j,31]
def skipSlot (t : Nat) := alu (.setp .gt 32 false) [t,127]
def skipZero (t : Nat) := alu (.setp .ne 32 false) [t,0]

-- This is a finite proof of the complete index domain, not test sampling.
theorem geometry : ∀ t : Fin 256,
    laneWord t = t.val%32 ∧ warpWord t = t.val/32 ∧
    readOffset t = 4*(t.val%8) ∧ writeOffset (warpWord t) = 4*(t.val/32) ∧
    predLane (warpWord t) = (t.val/32)-1 ∧
    zeroWarp (warpWord t) = (if t.val/32 = 0 then 1 else 0) ∧
    (skipWrite (laneWord t) = 0 ↔ t.val%32 = 31) ∧
    (skipSlot t = 0 ↔ t.val < 128) ∧ (skipZero t = 0 ↔ t.val = 0) := by
  decide +kernel

theorem idx_source : ∀ (j : Fin 32) (k : Fin 8),
    shflSrc .idx j k 31 = (k.val,true) := by decide +kernel

-- Scratch has only eight words. Only lanes 0..7 of the second scan
-- feed shfl.idx. Lanes 8..31 may wrap and are intentionally not used.
def scratch (v : Vec) (w : Nat) := warpResult v w 31
def secondInput (v : Vec) (j : Nat) := scratch v (j%8)
def second (v : Vec) := tree 5 (secondInput v)
def carry (v : Vec) (w j : Nat) :=
  let peer := (shflSrc .idx j (predLane w) 31).1
  alu .selp [0,second v peer,zeroWarp w]

def cta (v : Vec) (t : Nat) :=
  plus (carry v (t/32) (t%32)) (warpResult v (t/32) (t%32))
def mass (v : Vec) (lane : Nat) := second v (shflSrc .idx lane 7 31).1

section
variable {v P : Vec} (p : Good P)
    (input : ∀ i < 256, v i = delta P i (i+1))
include p input

theorem scratch_ok (w : Nat) (hw : w < 8) :
    scratch v w = delta P (32*w) (32*(w+1)) := by
  unfold scratch
  rw [warp_ok p input w 31 hw (by decide), show 32*w+31+1 = 32*(w+1) by omega]

theorem second_ok (w : Nat) (hw : w < 8) : second v w = P (32*(w+1)) := by
  have h (j) (hj : j < 8) :
      secondInput v j = delta (fun k => P (32*k)) j (j+1) := by
    unfold secondInput
    rw [Nat.mod_eq_of_lt hj]
    exact scratch_ok p input _ hj
  exact inclusive (stride p 32) h w hw (by omega)

theorem carry_ok (w j : Nat) (hw : w < 8) (hj : j < 32) :
    carry v w j = P (32*w) := by
  have a := geometry ⟨w*32,by omega⟩
  simp only [show w * 32 / 32 = w by omega] at a
  obtain ⟨_,h,_,_,pred,z,_⟩ := a
  rw [h] at pred z
  unfold carry
  rw [pred,z,idx_source ⟨j,hj⟩ ⟨w-1,by omega⟩]
  by_cases e : w = 0
  · subst w
    rw [ite_eq_left rfl]
    change 0 = P 0
    exact p.zero.symm
  · rw [ite_eq_right e]
    change second v (w-1) = _
    rw [second_ok p input (w-1) (by omega), Nat.sub_add_cancel (by omega : 1 ≤ w)]

theorem cta_ok (t : Nat) (ht : t < 256) : cta v t = P (t+1) := by
  unfold cta
  rw [carry_ok p input _ _ (by omega) (by omega),warp_ok p input _ _ (by omega) (by omega),
    prepend p _ _ (by omega),show 32*(t/32)+t%32+1=t+1 by omega]

theorem mass_ok (j : Nat) (hj : j < 32) : mass v j = P 256 := by
  unfold mass
  rw [idx_source ⟨j,hj⟩ ⟨7,by decide⟩]
  exact second_ok p input 7 (by decide)
end

-- Exactly one store by the final lane of each warp per scratch word.
theorem scratch_writer (t w : Nat) (ht : t < 256) (_hw : w < 8) :
    (skipWrite (laneWord t) = 0 ∧ writeOffset (warpWord t) = 4*w) ↔
    t = 32*w+31 := by
  obtain ⟨_,_,_,a,_,_,b,_⟩ := geometry ⟨t,ht⟩
  change writeOffset (warpWord t) = 4*(t/32) at a
  change skipWrite (laneWord t) = 0 ↔ t%32 = 31 at b
  rw [a,b];omega

#print axioms geometry
#print axioms cta_ok
#print axioms mass_ok
end TS856.Scan
