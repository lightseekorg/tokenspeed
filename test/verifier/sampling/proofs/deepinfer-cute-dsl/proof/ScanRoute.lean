import ScanCompose
import ScanPTX
import ScanStores

namespace TS856.Scan
open Lachesis Lachesis.Front TwoLevel FixedSelection
set_option maxHeartbeats 4500000
set_option maxRecDepth 80000

-- Input to the outer scan is eight already-accumulated group words per
-- thread. The PTX produces their chunk sum. A failed projection would put
-- an impossible word in the vector. pack_ok rules this out everywhere.
def fromPack (d : KDecoded) (v : Vec) (t : Nat) :=
  (getResult (window d 5569 7) (fun _ => 0) (start v t) 5252).getD (2^32)

theorem pack_eq (v : Vec) : fromPack raw.program v = chunk v := by
  funext t
  rw [fromPack,pack_ok]
  rfl

def projectedOuter (d : KDecoded) (v : Vec) (base t j : Nat) : Option (Nat × Nat) := do
  let w ← (pipeline d false false (fromPack d v) (t/32)).map (fun f => f (t%32))
  let stores ← sends (window d 5639 13) (dataRegs v base t w)
  (flatten stores)[j]?

def projectedInner (d : KDecoded) (g : List Nat) (base t : Nat) : Option (Nat × Nat) := do
  let w ← (pipeline d true false (loadSlot g) (t/32)).map (fun f => f (t%32))
  let stores ← sends (window d 5884 4)
    (put (put (rootRegs base t) 42 (plus base (slotBase t))) 5558 w)
  (flatten stores)[0]?

def projectedZero (d : KDecoded) (base : Nat) : Option (Nat × Nat) := do
  let stores ← sends (window d 5636 3) (rootRegs base 0)
  (flatten stores)[0]?

theorem outer_ok (v : Vec) (base t j : Nat) (space : base+8228 ≤ 2^32)
    (ht : t < 256) (hj : j<8) :
    projectedOuter raw.program v base t j =
    some (base + 4*(8*t+j+1)+32, written v t j) := by
  simp only [projectedOuter,pack_eq,ptx_prefix pinned false _ _ ht,
    Option.bind_eq_bind,Option.bind_some,group_writes]
  rw [field v base t j hj,(group_addr _ _ _ space ht hj).1]

theorem inner_ok (g : List Nat) (base t : Nat) (space : base+8228 ≤ 2^32)
    (ht : t < 128) :
    projectedInner raw.program g base t =
    some (base+4*(t+1)+32, cta (loadSlot g) t) := by
  have en : skipSlot t=0 := (geometry ⟨t,by omega⟩).2.2.2.2.2.2.2.1.mpr ht
  simp only [projectedInner,ptx_prefix pinned true _ t (by omega),
    Option.bind_eq_bind,Option.bind_some,slot_writes,en,ite_true,(slot_addr base t space ht).1]
  rfl

theorem zero_ok (base : Nat) : projectedZero raw.program base = some (base+32,0) := by
  unfold projectedZero
  rw [zero_write,ite_eq_left (by decide : skipZero 0 = 0)]
  rfl

-- The following maps are the quiescent images after the corresponding
-- barriers. Every live cell below must have a concrete producer. No query
-- is answered by an assumed prefix function.
def storedAt (addr : Nat) (store : Option (Nat × Nat)) : Nat :=
  match store with
  | some (a,v) => if a = addr then v else 2^32
  | none => 2^32

def outerImage (d : KDecoded) (xs : List Nat) (base : Nat) (old : Memory) : Memory :=
  fun addr =>
    if addr=base+32 then storedAt addr (projectedZero d base)
    else if base+36 ≤ addr ∧ addr < base+8228 ∧ (addr-base-36)%4=0 then
      let u := (addr-base-36)/4
      storedAt addr (projectedOuter d (fromList xs) base (u/8) (u%8))
    else old addr

def innerImage (d : KDecoded) (g : List Nat) (base : Nat) (old : Memory) : Memory :=
  fun addr =>
    if base+36 ≤ addr ∧ addr < base+548 ∧ (addr-base-36)%4=0 then
      storedAt addr (projectedInner d g base ((addr-base-36)/4))
    else old addr

theorem outer_image (xs : List Nat) (base : Nat) (old : Memory) (space : base+8228 ≤ 2^32) :
    outerImage raw.program xs base old = writeOuter base xs old := by
  funext addr
  unfold outerImage writeOuter
  split
  · subst addr;rw [zero_ok];simp [storedAt]
  split
  · dsimp only
    let i := (addr-base-36)/4
    have a : i/8 < 256 := by unfold i;omega
    have b : i%8 < 8 := by omega
    rw [outer_ok _ _ _ _ space a b]
    have eq : base + 4*(8*(i/8)+i%8+1)+32 = addr := by unfold i;omega
    simp only [storedAt,eq,ite_true]
    rfl
  · rfl

theorem inner_image (g : List Nat) (base : Nat) (old : Memory) (space : base+8228 ≤ 2^32) :
    innerImage raw.program g base old = writeInner base g old := by
  funext addr
  unfold innerImage writeInner
  split
  · rw [inner_ok _ _ _ space (by omega)]
    rw [show base + 4*((addr-base-36)/4+1)+32 = addr by omega]
    simp [storedAt]
  · rfl

def after (d : KDecoded) (rows : Groups) (base : Nat) (old tmp : Memory) (i : Nat) :=
  innerImage d ((fill rows)[i]?.getD []) base
    (clobber base tmp (outerImage d (weights rows) base old))

def bounded (d : KDecoded) (a : Bank) (xs : List Nat) (x : Nat) : Option Nat := do
  let z ← (pipeline d false true (fromPack d (fromList xs)) 0).map (fun f => f 7)
  getResult (window d 5791 6) (fun _ => 0) (put (put a 5463 x) 5319 z) 5470

theorem bounded_ok (a : Bank) (xs : List Nat) (x : Nat) (len : xs.length=2048)
    (nz : 0<xs.sum) (lim : xs.sum<2^32) :
    bounded raw.program a xs x = some (reduceWord x (totalWord xs)) := by
  simp only [bounded,pack_eq,ptx_total pinned false _ 0 7 (by decide),Option.bind_eq_bind,Option.bind_some]
  change getResult _ _ (put (put a 5463 x) 5319 (totalWord xs)) 5470 = _
  rw [totalWord_ok _ lim len,draw_register a x _ nz lim,(draw_ok x xs.sum nz lim).1]

def algorithm (d : KDecoded) (a : Bank) (rows : Groups) (base x : Nat)
    (old tmp : Memory) : Option Nat := do
  let r ← bounded d a (weights rows) x
  choose d a (outerImage d (weights rows) base old) (after d rows base old tmp) base r

theorem raw_result (a : Bank) {rows : Groups} (row : Row rows) (base x : Nat)
    (space : base+8228 ≤ 2^32) (old tmp : Memory) :
    algorithm raw.program a rows base x old tmp =
      token 2048 (draw (fill rows) (convert x % (rows.map List.sum).sum)) ∧
    ∃ id < 163840, algorithm raw.program a rows base x old tmp = some id := by
  obtain ⟨shape,eq⟩ := sizes row
  have len : (weights rows).length=2048 := by simp [weights,shape]
  have z := bounded_ok a (weights rows) x len (by rw [eq];exact row.nonzero)
    (by rw [eq];exact row.fits)
  have inner : after raw.program rows base old tmp = secondTable rows base old tmp := by
    funext i
    rw [after,inner_image _ _ _ space,outer_image _ _ _ space]
    rfl
  simp only [algorithm,z,Option.bind_eq_bind,Option.bind_some,inner,outer_image _ _ _ space]
  exact selection row base x space a old tmp
#print axioms raw_result
end TS856.Scan
