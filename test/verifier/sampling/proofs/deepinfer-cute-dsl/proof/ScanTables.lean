import ScanCTA
import Selection
namespace TS856.Scan
open Lachesis TwoLevel FixedSelection
set_option maxHeartbeats 4000000

-- Each thread owns eight consecutive groups. Reproduce the register
-- chain and use the carry returned by the block-wide inclusive scan.
def localSum (v : Vec) (t : Nat) : Nat → Nat
  | 0 => 0
  | 1 => v (8*t)
  | 2 => plus (v (8*t+1)) (v (8*t))
  | j+3 => plus (localSum v t (j+2)) (v (8*t+(j+2)))

def chunk (v : Vec) : Vec := fun t => localSum v t 8
def beforeThread (v : Vec) (t : Nat) :=
  alu (.sub 32) [cta (chunk v) t, chunk v t]
def expand (v : Vec) (t : Nat) : Nat → Nat
  | 0 => beforeThread v t
  | j+1 => plus (expand v t j) (v (8*t+j))

-- PTX stores 1 + 2 + 4 individual prefix values, then uses the CTA
-- inclusive result directly for the eighth value.
def written (v : Vec) (t j : Nat) :=
  if j = 7 then cta (chunk v) t else expand v t (j+1)

section
variable {P v : Vec} (p : Good P) (input : ∀ i < 2048, v i = delta P i (i+1))
include p input

theorem chunk_ok (t : Nat) (ht : t < 256) :
    chunk v t = delta (fun i => P (8*i)) t (t+1) := by
  have e (k) (hk : k < 8) := input (8*t+k) (by omega)
  have init : localSum v t 2 = delta P (8*t) (8*t+2) := by
    rw [localSum, e 1 (by decide), input (8*t) (by omega), plus_comm]
    exact adjacent p (by omega) (by omega)
  have loop (k : Nat) (hk : k ≤ 6) :
      localSum v t (k+2) = delta P (8*t) (8*t+(k+2)) := by
    induction k with
    | zero => exact init
    | succ j ih =>
      change localSum v t (j+3) = delta P (8*t) (8*t+(j+3))
      rw [localSum, ih (by omega), e (j+2) (by omega)]
      exact adjacent p (by omega) (by omega)
  unfold chunk
  have val := loop 6 (by decide)
  change localSum v t 8 = delta P (8*t) (8*(t+1))
  rw [show 8*(t+1) = 8*t+(6+2) by omega]
  exact val

theorem thread_end (t : Nat) (ht : t < 256) : cta (chunk v) t = P (8*(t+1)) :=
  cta_ok (stride p 8) (chunk_ok p input) t ht

theorem thread_begin (t : Nat) (ht : t < 256) :
    beforeThread v t = P (8*t) := by
  unfold beforeThread
  rw [thread_end p input _ ht,chunk_ok p input _ ht]
  have := p.mono (show 8*t ≤ 8*(t+1) by omega)
  simp only [delta]
  rw [sub_ok (p.fits _) (by omega)]
  omega

theorem expanded (t j : Nat) (ht : t < 256) (hj : j ≤ 8) :
    expand v t j = P (8*t+j) := by
  induction j with
  | zero => exact thread_begin p input t ht
  | succ j ih =>
    rw [expand, ih (by omega), input (8*t+j) (by omega), prepend p _ _ (by omega)]
    rfl

theorem written_ok (t j : Nat) (ht : t < 256) (hj : j < 8) :
    written v t j = P (8*t+j+1) := by
  unfold written
  split
  · rw [thread_end p input t ht,show 8*(t+1) = 8*t+j+1 by omega]
  · exact expanded p input t (j+1) ht (by omega)
end

def fromList (xs : List Nat) : Vec := fun i => xs[i]?.getD 0

theorem entry_ok (xs : List Nat) (i : Nat) :
    fromList xs i = delta (pref xs) i (i+1) := by
  unfold fromList delta pref
  rw [List.take_add_one, List.sum_append]
  cases xs[i]? <;> simp

def outerValue (xs : List Nat) (i : Nat) :=
  if i = 0 then 0 else written (fromList xs) ((i-1)/8) ((i-1)%8)
def totalWord (xs : List Nat) := mass (chunk (fromList xs)) 7

theorem outerValue_ok (xs : List Nat) (fit : xs.sum < 2^32)
    (i : Nat) (bound : i ≤ 2048) : outerValue xs i = pref xs i := by
  unfold outerValue
  split
  · subst i; simp [pref]
  · rw [written_ok (goodPref xs fit) (fun i _ => entry_ok xs i) _ _ (by omega) (by omega)]
    congr 1;omega

theorem totalWord_ok (xs : List Nat) (fit : xs.sum < 2^32) (size : xs.length=2048) :
    totalWord xs = xs.sum := by
  have h := mass_ok (stride (goodPref xs fit) 8)
    (chunk_ok (goodPref xs fit) (fun i _ => entry_ok xs i)) 7 (by decide)
  change totalWord xs = pref xs 2048 at h
  rw [h,← size,pref,List.take_length]

-- Invalid input columns are forced to zero before the inner scan. The
-- selected group has exactly 80 unpadded slots for this specialization.
def loadSlot (g : List Nat) (t : Nat) :=
  if t < 80 then fromList g t else 0

theorem loadSlot_ok (g : List Nat) (pad : ∀ j w : Nat, g[j]? = some w → 80 ≤ j → w = 0)
    (t : Nat) : loadSlot g t = delta (pref g) t (t+1) := by
  rw [← entry_ok]
  unfold loadSlot
  split
  · rfl
  · unfold fromList
    cases he : g[t]? with
    | none => rfl
    | some x => simp [pad _ _ he (by omega)]

theorem innerValue_ok (g : List Nat) (pad : ∀ j w : Nat, g[j]? = some w → 80 ≤ j → w = 0)
    (fit : g.sum < 2^32) (t : Nat) (ht : t < 128) :
    cta (loadSlot g) t = pref g (t+1) :=
  cta_ok (goodPref g fit) (fun j _ => loadSlot_ok g pad j) _ (by omega)

#print axioms written_ok
#print axioms totalWord_ok
#print axioms innerValue_ok
end TS856.Scan
