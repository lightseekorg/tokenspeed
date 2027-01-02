import Words
import TwoLevel

namespace TS856
open Lachesis TwoLevel FixedSelection

-- The buffer is byte-addressed, with a 32-byte scratch prefix.
abbrev Memory := Nat → Nat
def address (base i : Nat) :=
  ofInt 32 ((alu (.add 32) [base,alu (.shl 32) [i,2]] : Nat) + (32:Int))

def Reads (base : Nat) (mem : Memory) (xs : List Nat) : Prop :=
  base + 8228 ≤ 2^32 ∧ ∀ i ≤ xs.length, mem (base + 4*i + 32) = pref xs i

def update (wide : Bool) (r l h m p : Nat) :=
  let flag := if wide then alu (.setp .lt 64 true) [r,p] else alu (.setp .lt 32 false) [r,p]
  let hi := alu .selp [m,h,flag]
  let lo := alu .selp [l,m,flag]
  let diff := alu (.sub 32) [hi,lo]
  let again := alu (.setp .gt 32 true) [diff,1]
  (lo,hi,again)

abbrev Round := Memory → Nat → Nat → Nat → Nat → Nat × Nat × Nat

def round (wide : Bool) : Round := fun mem base r l h =>
  let mid := middle l h
  update wide r l h mid (mem (address base mid))

theorem addr {base i : Nat} (space : base + 8228 ≤ 2^32) (b : i ≤ 2048) :
    address base i = base + 4*i + 32 := by
  unfold address
  rw [shl32 (by decide) (by omega), add32 (by omega)]
  unfold ofInt
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  omega

theorem step_ok (wide : Bool) (r p l h m : Nat) (hr : r < 2^32) (hp : p < 2^32)
    (lt : l ≤ m) (gt : m ≤ h) (cap : h ≤ 2048) :
    update wide r l h m p =
    if r < p then (l,m,if 1 < m-l then 1 else 0)
    else (m,h,if 1 < h-m then 1 else 0) := by
  unfold update
  rw [cmp32 hr hp, cmp64 hr hp]
  cases wide <;> by_cases c : r < p
  all_goals simp only [c, ite_true, ite_false, Bool.false_eq_true]
  all_goals first
    | change (l,m,alu (.setp .gt 32 true) [alu (.sub 32) [m,l],1]) = _
      rw [sub_ok (by omega) lt, again (by omega)]
    | change (m,h,alu (.setp .gt 32 true) [alu (.sub 32) [h,m],1]) = _
      rw [sub_ok (by omega) gt, again (by omega)]

-- No successful return on exhaustion. A successful execution must exit
-- at the emitted back-edge predicate, even on the last iteration.
def walk (f : Round) (mem : Memory) (base r : Nat) : Nat → Nat → Nat → Option Nat
  | 0, _, _ => none
  | n+1,l,h =>
    let t := f mem base r l h
    if t.2.2 = 0 then some t.1 else walk f mem base r n t.1 t.2.1

theorem walk_ok {xs : List Nat} {base r k : Nat} {mem : Memory}
    (wide : Bool) (reads : Reads base mem xs) (limit : xs.length ≤ 2048)
    (small : xs.sum < 2^32) (cut : Cut xs r k)
    (n lo hi : Nat) (left : lo ≤ k) (right : k < hi) (endpt : hi ≤ xs.length)
    (span : hi - lo = 2^(n+1)) :
    walk (round wide) mem base r (n+1) lo hi = some k := by
  have hh (j : Nat) : pref xs j < 2^32 := by
    have sums := congrArg List.sum (List.take_append_drop j xs)
    rw [List.sum_append] at sums
    unfold pref
    omega
  have rr := Nat.lt_trans cut.right (hh _)
  induction n generalizing lo hi with
  | zero =>
    have t := cut.test ((lo+hi)/2)
    rw [walk]
    simp only [round, middle_ok lo hi (by omega) (by omega),
      addr reads.1 (show (lo+hi)/2 ≤ 2048 by omega), reads.2 _ (show (lo+hi)/2 ≤ xs.length by omega),
      step_ok wide _ _ lo hi _ rr (hh _) (show lo ≤ (lo+hi)/2 by omega) (by omega) (by omega)]
    by_cases c : r < pref xs ((lo+hi)/2)
    · rw [ite_eq_left c, ite_eq_right (show ¬1 < (lo+hi)/2 - lo by omega)]
      simp [show lo = k by omega]
    · rw [ite_eq_right c, ite_eq_right (show ¬1 < hi - (lo+hi)/2 by omega)]
      simp [show (lo+hi)/2 = k by omega]
  | succ n ih =>
    have t := cut.test ((lo+hi)/2)
    rw [Nat.two_pow_succ (n+1)] at span
    have pow := Nat.two_pow_pos n
    have pos : 1 < 2^(n+1) := by rw [Nat.two_pow_succ]; omega
    rw [walk]
    simp only [round, middle_ok lo hi (by omega) (by omega),
      addr reads.1 (show (lo+hi)/2 ≤ 2048 by omega), reads.2 _ (show (lo+hi)/2 ≤ xs.length by omega),
      step_ok wide _ _ lo hi _ rr (hh _) (show lo ≤ (lo+hi)/2 by omega) (by omega) (by omega)]
    by_cases c : r < pref xs ((lo+hi)/2)
    · simp only [c, ite_true, show 1 < (lo+hi)/2 - lo by omega, Nat.one_ne_zero, ite_false]
      apply ih <;> omega
    · simp only [c, ite_false, show 1 < hi - (lo+hi)/2 by omega, Nat.one_ne_zero, ite_true]
      apply ih <;> omega

#print axioms walk_ok
end TS856
