import ScanTables
namespace TS856.Scan
open Lachesis TwoLevel
set_option maxHeartbeats 5000000

-- Byte offsets of thread-local stores. The vectors start at +40 (x2)
-- and +48 (x4). All offsets here include the scratch region.
def groupBase (t : Nat) := alu (.shl 32) [alu (.shl 32) [t,3],2]
def slotBase (t : Nat) := alu (.shl 32) [t,2]
def storeDelta (j : Nat) :=
  if j = 0 then 36 else if j < 3 then 40 + 4*(j-1)
  else if j < 7 then 48 + 4*(j-3) else 64

theorem delta_addr (j : Nat) (bound : j < 8) : storeDelta j = 36+4*j := by
  unfold storeDelta
  split_ifs <;> omega

theorem group_addr (base t j : Nat) (space : base+8228 ≤ 2^32)
    (ht : t < 256) (hj : j < 8) :
    plus base (groupBase t) + storeDelta j = base+4*(8*t+j+1)+32 ∧
    plus base (groupBase t) + storeDelta j + 4 ≤ base+8228 := by
  unfold groupBase plus
  rw [shl32 (x:=t) (k:=3) (by decide) (by omega),shl32 (by decide) (by omega),add32 (by omega),delta_addr _ hj]
  omega

theorem group_unique (t u j k : Nat) (hj : j<8) (hk : k<8)
    (overlap : 8*t+j = 8*u+k) : t=u ∧ j=k := by omega

theorem aligned (base t : Nat) (align : base%16=0) :
    (base+32*t+40)%8=0 ∧ (base+32*t+48)%16=0 ∧ (base+32*t+64)%4=0 := by omega

theorem slot_addr (base t : Nat) (space : base+8228 ≤ 2^32) (ht : t < 128) :
    plus base (slotBase t)+36 = base+4*(t+1)+32 ∧
    plus base (slotBase t)+36+4 ≤ base+548 := by
  unfold slotBase plus
  rw [shl32 (by decide) (by omega),add32 (by omega)]
  omega

-- The stores are indexed by their emitting thread, not by a supplied CDF.
-- All words not being written can contain arbitrary previous data.
def writeOuter (base : Nat) (xs : List Nat) (old : Memory) : Memory := fun addr =>
  if addr = base+32 then 0
  else if base+36 ≤ addr ∧ addr < base+8228 ∧ (addr-base-36)%4=0 then
    let u := (addr-base-36)/4
    written (fromList xs) (u/8) (u%8)
  else old addr

def writeInner (base : Nat) (g : List Nat) (old : Memory) : Memory := fun addr =>
  if base+36 ≤ addr ∧ addr < base+548 ∧ (addr-base-36)%4=0 then
    cta (loadSlot g) ((addr-base-36)/4)
  else old addr

-- Scratch writes are separate and can change all eight words of scratch.
def clobber (base : Nat) (scratchData old : Memory) : Memory :=
  fun addr => if addr < base+32 then scratchData addr else old addr

theorem stores_outer (base t j : Nat) (xs : List Nat) (old : Memory)
    (space : base+8228 ≤ 2^32) (ht : t<256) (hj : j<8) :
    writeOuter base xs old (plus base (groupBase t)+storeDelta j) = written (fromList xs) t j := by
  rw [(group_addr base t j space ht hj).1]
  unfold writeOuter
  split
  · omega
  split
  · dsimp only
    congr 1 <;> omega
  · omega

theorem stores_inner (base t : Nat) (g : List Nat) (old : Memory)
    (space : base+8228 ≤ 2^32) (ht : t<256) (enabled : skipSlot t=0) :
    writeInner base g old (plus base (slotBase t)+36) = cta (loadSlot g) t := by
  have b : t<128 := (geometry ⟨t,ht⟩).2.2.2.2.2.2.2.1.mp enabled
  rw [(slot_addr base t space b).1]
  unfold writeInner
  split
  · congr 1;omega
  · omega

theorem reads_outer (xs : List Nat) (base : Nat) (old : Memory)
    (space : base+8228 ≤ 2^32) (size : xs.length=2048) (fit : xs.sum < 2^32) :
    Reads base (writeOuter base xs old) xs := by
  refine ⟨space, fun i hi => ?_⟩
  cases i with
  | zero => simp [writeOuter,pref]
  | succ j =>
    have tj : j/8<256 := by omega
    have sj : j%8<8 := by omega
    have a := (group_addr base _ _ space tj sj).1
    rw [show base+4*(j+1)+32 = plus base (groupBase (j/8))+storeDelta (j%8) by omega,
      stores_outer _ _ _ _ _ space tj sj, written_ok (goodPref xs fit)
        (fun i _ => entry_ok xs i) _ _ tj sj, show 8*(j/8)+j%8+1 = j+1 by omega]

theorem reads_inner (g : List Nat) (base : Nat) (mem : Memory)
    (space : base+8228 ≤ 2^32) (size : g.length=128) (fit : g.sum < 2^32)
    (pad : ∀ j w : Nat, g[j]?=some w → 80 ≤ j → w=0)
    (zero : mem (base+32)=0) :
    Reads base (writeInner base g mem) g := by
  refine ⟨space, fun i hi => ?_⟩
  cases i with
  | zero => simp [writeInner,pref,zero]
  | succ t =>
    have ht : t<128 := by omega
    have enabled : skipSlot t = 0 := (geometry ⟨t,by omega⟩).2.2.2.2.2.2.2.1.mpr ht
    rw [← (slot_addr base t space ht).1, stores_inner _ _ _ _ space (by omega) enabled,
        innerValue_ok g pad fit t ht]

#print axioms stores_outer
#print axioms stores_inner
#print axioms reads_outer
#print axioms reads_inner
end TS856.Scan
