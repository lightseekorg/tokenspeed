import Model.Syntax
import Loop
namespace TS856.Scan
open Lachesis TwoLevel
set_option maxHeartbeats 3000000

abbrev Vec := Nat → Nat

-- P is an exclusive prefix function, extended by its last value.
structure Good (P : Vec) : Prop where
  zero : P 0 = 0
  mono : ∀ {i j}, i ≤ j → P i ≤ P j
  fits : ∀ i, P i < 2^32

theorem goodPref (xs : List Nat) (h : xs.sum < 2^32) : Good (pref xs) := by
  refine ⟨by simp [pref], fun {_ _} e => prefix_mono e, fun i => ?_⟩
  have b := congrArg List.sum (List.take_append_drop i xs)
  rw [List.sum_append] at b
  unfold pref
  omega

def delta (P : Vec) (a b : Nat) := P b - P a

def plus (x y : Nat) := alu (.add 32) [x,y]

theorem adjacent {P : Vec} (p : Good P) {a b c : Nat} (ab : a ≤ b) (bc : b ≤ c) :
    plus (delta P a b) (delta P b c) = delta P a c := by
  have := p.mono ab
  have := p.mono bc
  have := p.fits c
  unfold plus delta
  rw [add32 (by omega)]
  omega

theorem plus_comm (a b : Nat) : plus a b = plus b a := by
  change (a+b)%2^32 = (b+a)%2^32
  rw [Nat.add_comm]

theorem prepend {P : Vec} (p : Good P) (a b : Nat) (ab : a ≤ b) :
    plus (P a) (delta P a b) = P b := by
  have x := adjacent p (Nat.zero_le a) ab
  simpa only [delta, p.zero, Nat.sub_zero] using x

theorem stride {P : Vec} (p : Good P) (n : Nat) : Good (fun j => P (n*j)) :=
  ⟨by simp [p.zero], fun {_ _} h => p.mono (Nat.mul_le_mul_left _ h), fun _ => p.fits _⟩

-- The incoming array is one warp, indexed by its 0-based lane.
def shifted (offset : Nat) (v : Vec) (lane : Nat) :=
  v (shflSrc .up lane offset 0).1

def stage (offset : Nat) (v : Vec) (lane : Nat) :=
  plus (v lane) (if offset ≤ lane then shifted offset v lane else 0)

def tree : Nat → Vec → Vec
  | 0, v => v
  | k+1, v => stage (2^k) (tree k v)

theorem up_source {d i : Nat} (bound : d < 32) (active : d ≤ i) :
    (shflSrc .up i d 0).1 = i-d := by
  simp [shflSrc, Nat.mod_eq_of_lt bound, active]

-- At stage k, lane i holds exactly the last min(i+1,2^k) inputs.
-- A partial last warp and a vector shorter than 32 are permitted here.
theorem tree_ok {v P : Vec} (p : Good P) {n : Nat}
    (input : ∀ j < n, v j = delta P j (j+1))
    (k i : Nat) (depth : k ≤ 5) (hi : i < n) :
    tree k v i = delta P (i+1-2^k) (i+1) := by
  induction k generalizing i with
  | zero => simpa [tree] using input i hi
  | succ k ih =>
    have lim := Nat.pow_le_pow_right (by decide : 0 < 2) (show k ≤ 4 by omega)
    have pos := Nat.two_pow_pos k
    rw [tree,stage,Nat.two_pow_succ]
    by_cases step : 2^k ≤ i
    · rw [ite_eq_left step, shifted,up_source (by omega) step, ih i (by omega) hi,
        ih (i-2^k) (by omega) (by omega), plus_comm]
      rw [show i-2^k+1 = i+1-2^k by omega,
          show i+1-2^k-2^k = i+1-(2^k+2^k) by omega]
      exact adjacent p (by omega) (by omega)
    · rw [ite_eq_right step, ih i (by omega) hi]
      have := p.fits (i+1)
      unfold plus delta
      rw [add32 (by omega), show i+1-2^k = 0 by omega,
        show i+1-(2^k+2^k) = 0 by omega, Nat.add_zero]

theorem inclusive {v P : Vec} (p : Good P) {n : Nat}
    (input : ∀ j < n, v j = delta P j (j+1))
    (i : Nat) (active : i < n) (lane : i < 32) : tree 5 v i = P (i+1) := by
  rw [tree_ok p input 5 i (by decide) active, show i+1-2^5=0 by omega, delta, p.zero, Nat.sub_zero]

def prior (P : Vec) (w : Nat) := fun k => delta P (32*w) (32*w+k)
def warpInput (v : Vec) (w : Nat) := fun k => v (32*w+k)
def warpResult (v : Vec) (w j : Nat) := tree 5 (warpInput v w) j

theorem prior_good {P : Vec} (p : Good P) (w : Nat) : Good (prior P w) := by
  unfold prior delta
  refine ⟨by simp, ?_, ?_⟩
  · intro i j ij
    have := p.mono (Nat.add_le_add_left ij (32*w))
    omega
  · intro i
    have := p.fits (32*w+i)
    omega

theorem warp_ok {P v : Vec} (p : Good P)
    (input : ∀ i < 256, v i = delta P i (i+1))
    (w j : Nat) (hw : w < 8) (hj : j < 32) :
    warpResult v w j = delta P (32*w) (32*w+j+1) := by
  have h (k : Nat) (hk : k < 32) :
      warpInput v w k = delta (prior P w) k (k+1) := by
    unfold warpInput
    rw [input _ (by omega)]
    have := p.mono (show 32*w ≤ 32*w+k by omega)
    have := p.mono (show 32*w+k ≤ 32*w+k+1 by omega)
    simp only [delta,prior,← Nat.add_assoc]
    omega
  exact inclusive (prior_good p w) h j hj hj

end TS856.Scan
