import Model.Alu

/- The PTX arithmetic of the two upper-bound search loops. No new machine
   arithmetic is defined here. All operations are Lachesis AluOp.apply.
   Words are natural numbers, signed comparisons use the modeled signs. -/
namespace TS856
open Lachesis
def alu := AluOp.apply

def middle (l h : Nat) :=
  let x := alu (.add 32) [l,h]
  let a := alu (.shr 32 false) [x,31]
  let t := alu (.add 32) [x,a]
  let q := alu (.shr 32 true) [t,1]
  let b := alu (.and 32) [t,4294967294]
  let odd := alu (.setp .ne 32 false) [x,b]
  let neg := alu (.setp .lt 32 true) [x,0]
  let both := alu (.and 1) [neg,odd]
  let corr := alu .selp [4294967295,0,both]
  alu (.add 32) [q,corr]

def byteIndex (m : Nat) :=
  alu (.add 32) [0,alu (.shl 32) [m,2]]

def slotColumn (g j : Nat) :=
  alu (.add 32) [g,alu (.shl 32) [j,11]]

def finalID (g j : Nat) :=
  alu (.add 32) [alu (.shl 32) [j,11],g]

theorem add32 {x y : Nat} (h : x + y < 2^32) : alu (.add 32) [x,y] = x+y :=
  Nat.mod_eq_of_lt h

theorem shl32 {x k : Nat} (hk : k ≤ 32) (h : x*2^k < 2^32) :
    alu (.shl 32) [x,k] = x*2^k := by
  change (x <<< Nat.min (k % 2^32) 32) % 2^32 = _
  have e : Nat.min (k % 2^32) 32 = k := by
    rw [Nat.mod_eq_of_lt (show k < 2^32 by omega)]
    exact Nat.min_eq_left hk
  rw [e, Nat.shiftLeft_eq, Nat.mod_eq_of_lt h]

theorem toInt32 {x : Nat} (h : x < 2^31) : Lachesis.toInt 32 x = (x : Int) := by
  unfold Lachesis.toInt
  rw [Nat.mod_eq_of_lt (show x < 2^32 by omega)]
  exact ite_eq_left h

theorem nonneg32 {x : Nat} (h : x < 2^31) :
    alu (.setp .lt 32 true) [x,0] = 0 := by
  change (if Cmp.on .lt 32 true x 0 then 1 else 0) = 0
  simp [Cmp.on, Cmp.test, toInt32 h, toInt32 (show 0 < 2^31 by decide)]

theorem shr31 {x : Nat} (h : x < 2^31) : alu (.shr 32 false) [x,31] = 0 := by
  change (x % 2^32) >>> 31 = 0
  rw [Nat.mod_eq_of_lt (show x < 2^32 by omega), Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt h]

theorem half32 {x : Nat} (h : x < 2^31) : alu (.shr 32 true) [x,1] = x / 2 := by
  change ofInt 32 (Lachesis.toInt 32 x / 2) = _
  rw [toInt32 h]
  unfold ofInt
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  omega

theorem clear (x : Nat) : alu (.and 1) [0,x] = 0 := by
  change (0 &&& x) % 2^1 = 0
  rw [Nat.zero_and]; rfl

theorem middle_ok (l h : Nat) (hl : l ≤ h) (hh : h ≤ 2048) :
    middle l h = (l+h)/2 := by
  have b : l+h < 2^31 := by omega
  have a : l+h+0 < 2^32 := by omega
  unfold middle
  simp only [add32 (show l+h < 2^32 by omega), shr31 b, add32 a, Nat.add_zero,
    half32 b, nonneg32 b, clear]
  change alu (.add 32) [(l+h)/2,0] = _
  rw [add32 (by omega), Nat.add_zero]

theorem byteIndex_ok (m : Nat) (b : m ≤ 2048) :
    byteIndex m = m*4 ∧ byteIndex m+32 < 8228 := by
  unfold byteIndex
  rw [shl32 (by decide) (by omega), add32 (by omega)]
  omega

theorem slot_ok (g j : Nat) (hg : g < 2048) (hj : j < 256) :
    slotColumn g j = g + 2048*j ∧ (slotColumn g j < 163840 ↔ j < 80) := by
  unfold slotColumn
  rw [shl32 (by decide) (by omega), add32 (by omega)]
  omega

theorem id_ok (g j : Nat) (hg : g < 2048) (hj : j < 128) :
    finalID g j = g + 2048*j := by
  unfold finalID
  rw [shl32 (by decide) (by omega), add32 (by omega)]
  omega

theorem sub_ok {w x y : Nat} (b : x < 2^w) (o : y ≤ x) : alu (.sub w) [x,y] = x-y := by
  change ofInt w ((x:Int)-y) = _
  unfold ofInt
  have b' : (x:Int) < 2^w := by exact_mod_cast b
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  omega

theorem cmp32 {x y : Nat} (b : x < 2^32) (c : y < 2^32) :
    alu (.setp .lt 32 false) [x,y] = if x < y then 1 else 0 := by
  change (if Cmp.on .lt 32 false x y then 1 else 0) = _
  change (if decide (((x % 2^32 : Nat) : Int) < ((y % 2^32 : Nat) : Int)) = true then 1 else 0) = _
  rw [Nat.mod_eq_of_lt b, Nat.mod_eq_of_lt c]
  simp

theorem cmp64 {x y : Nat} (b : x < 2^32) (c : y < 2^32) :
    alu (.setp .lt 64 true) [x,y] = if x < y then 1 else 0 := by
  change (if Cmp.on .lt 64 true x y then 1 else 0) = _
  have a {z : Nat} (hz : z < 2^32) : Lachesis.toInt 64 z = (z:Int) := by
    unfold Lachesis.toInt
    rw [Nat.mod_eq_of_lt (show z < 2^64 by omega)]
    exact ite_eq_left (by omega)
  simp [Cmp.on, Cmp.test, a b, a c]

theorem again {x : Nat} (b : x < 2^31) :
    alu (.setp .gt 32 true) [x,1] = if 1 < x then 1 else 0 := by
  change (if Cmp.on .gt 32 true x 1 then 1 else 0) = _
  simp [Cmp.on,Cmp.test,toInt32 b, toInt32 (show 1 < 2^31 by decide)]
  split <;> split <;> omega

#print axioms middle_ok
#print axioms id_ok
end TS856
