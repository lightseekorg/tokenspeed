import ScanRoute
import ScanVisibility
namespace TS856.Scan
open Lachesis Lachesis.Exec TwoLevel
set_option maxHeartbeats 4000000
set_option maxRecDepth 60000

variable {I : Ids} {E : Type} {X : Exec I E} [Fintype I.Th]
    {W : I.Cta → I.Loc} [∀ c, I.Lone (W c)]
    {Q N : I.Cta → Nat} {wt : I.Th → Nat} {ι ρ : E → Nat}
    {c : I.Cta} {a : Option Nat} {writer reader : E} {origin : Nat}
    (ok : X.Admitted) (rounds : X.Rounds W Q N wt ι ρ)
include ok rounds

-- A scratch read obtains the sum from the last lane of the producing warp.
-- This works for both scans, including repeated copies of each word.
theorem scratch_read {v P : Vec} (p : Good P)
    (input : ∀ i < 256, v i = delta P i (i+1)) (inner : Bool) (lane : Nat)
    (epoch : Epoch X W ρ c a (lane%8) origin writer reader)
    (write : X.wv writer = .num (firstStage raw.program inner v (lane%8) 31)) :
    X.rv reader = .num (delta P (32*(lane%8)) (32*(lane%8+1))) := by
  change X.wv writer = .num (scratchStage raw.program inner v lane) at write
  rw [scratch_project pinned,secondInput,scratch_ok p input _ (by omega)] at write
  apply visible ok rounds epoch write
  unfold delta
  exact Nat.lt_of_le_of_lt (Nat.sub_le ..) (p.fits _)

-- The premise relates a write event to the decoded store, not to the
-- expected prefix. Address, value and read-from conclusions follow.
theorem outer_read (xs : List Nat) (fit : xs.sum < 2^32)
    {base t j addr value : Nat} (space : base+8228 ≤ 2^32) (ht : t < 256) (hj : j<8)
    (epoch : Epoch X W ρ c a (8 + (8*t+j+1)) origin writer reader)
    (out : projectedOuter raw.program (fromList xs) base t j = some (addr,value))
    (write : X.wv writer = .num value) :
    addr = base + 4*(8*t+j+1)+32 ∧ X.rv reader = .num (pref xs (8*t+j+1)) := by
  rw [outer_ok _ _ _ _ space ht hj,
      written_ok (goodPref xs fit) (fun i _ => entry_ok xs i) _ _ ht hj] at out
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj out)
  exact ⟨rfl, visible ok rounds epoch write ((goodPref xs fit).fits _)⟩

theorem inner_read (g : List Nat) (fit : g.sum < 2^32)
    (pad : ∀ j w : Nat, g[j]?=some w → 80 ≤ j → w=0)
    {base t addr value : Nat} (space : base+8228 ≤ 2^32) (ht : t < 128)
    (epoch : Epoch X W ρ c a (9+t) origin writer reader)
    (out : projectedInner raw.program g base t = some (addr,value))
    (write : X.wv writer = .num value) :
    addr = base + 4*(t+1)+32 ∧ X.rv reader = .num (pref g (t+1)) := by
  rw [inner_ok _ _ _ space ht,innerValue_ok g pad fit t ht] at out
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj out)
  exact ⟨rfl, visible ok rounds epoch write ((goodPref g fit).fits _)⟩

theorem zero_read {base addr value : Nat}
    (epoch : Epoch X W ρ c a 8 origin writer reader)
    (out : projectedZero raw.program base = some (addr,value))
    (write : X.wv writer = .num value) :
    addr = base + 32 ∧ X.rv reader = .num 0 := by
  rw [zero_ok] at out
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj out)
  exact ⟨rfl,visible ok rounds epoch write (by decide)⟩

#print axioms scratch_read
#print axioms outer_read
#print axioms inner_read
#print axioms zero_read
end TS856.Scan
