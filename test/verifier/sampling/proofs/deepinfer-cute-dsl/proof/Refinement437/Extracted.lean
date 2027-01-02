-- Generated functional model definitions for DeepInfer CuTe DSL verification.
import Refinement437.TwoLevel

namespace Refinement437.Extracted
open _root_.TwoLevel

def cudaNext (xs : List Nat) (r lo hi : Nat) : Option (Nat × Nat) :=
  if ((hi - lo) > 1) then
    if ((pref xs ((lo + hi) / 2)) > r) then some (lo, ((lo + hi) / 2)) else some (((lo + hi) / 2), hi)
  else none

def cudaRest (xs : List Nat) (r g : Nat) : Nat :=
  (r - (pref xs g))

def cudaID (g n slot : Nat) : Nat :=
  (g + (n * slot))

def npuGroup (xs : List Nat) (r : Nat) : Nat :=
  (List.range xs.length).foldr
    (fun j acc => min (if ((pref xs (j + 1)) > r) then j else (xs.length - 1)) acc)
    (xs.length - 1)

def npuRest (xs : List Nat) (r g : Nat) : Nat :=
  (r - (if (g > 0) then (pref xs (max (g - 1) 0 + 1)) else 0))

def safeAddress (g n s v : Nat) : Nat :=
  (if ((g + (s * n)) < v) then (g + (s * n)) else 0)

def npuNext (xs : List Nat) (r lo hi : Nat) : Nat × Nat :=
  ((if ((pref xs ((lo + hi) / 2 + 1)) > r) then lo else (((lo + hi) / 2) + 1)),
   (if ((pref xs ((lo + hi) / 2 + 1)) > r) then ((lo + hi) / 2) else hi))

def npuID (g n slot : Nat) : Nat :=
  (g + (slot * n))

def cudaWeight (u : Nat) : Nat :=
  min ((u / 2 ^ 118) % 2 ^ 32) 2147483647

def npuWeight (u : Nat) : Nat :=
  if u ≥ 2 ^ 149 then 2147483647 else min (u / 2 ^ 118) 2147483520

def lseIndex (item lane threads : Nat) : Nat :=
  (((((item / 8) * threads) * 8) + (lane * 8)) + (item % 8))

def filterIndex (item lane threads : Nat) : Nat :=
  (((((item / 8) * threads) * 8) + (lane * 8)) + (item % 8))

end Refinement437.Extracted
