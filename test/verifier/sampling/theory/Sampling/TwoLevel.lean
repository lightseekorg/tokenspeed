module

public import Sampling.FixedSelection

@[expose] public section

/-! Source-level functional models for two-level integer prefix-sum selection.
Both binary-search and parallel-minimum/bounded-round models consume the same
exact group and slot prefix sums. No floating-point computation, device
execution, or RNG is axiomatized. -/
namespace Sampling.TwoLevel
open Sampling.FixedSelection

def pref (xs : List Nat) (k : Nat) := (xs.take k).sum

theorem prefix_mono {xs : List Nat} {a b : Nat} (h : a ≤ b) :
    pref xs a ≤ pref xs b := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    simp [ha]
  | succ b ih =>
    by_cases hab : a ≤ b
    · have h1 := ih hab
      unfold pref at *
      rw [List.take_add_one, List.sum_append]
      omega
    · have he : a = b + 1 := by omega
      exact he ▸ Nat.le_refl _

/-- `k` is the unique positive-width interval containing `r`. -/
structure Cut (xs : List Nat) (r k : Nat) : Prop where
  valid : k < xs.length
  left : pref xs k ≤ r
  right : r < pref xs (k + 1)

theorem Cut.test {xs : List Nat} {r k : Nat} (h : Cut xs r k) (j : Nat) :
    r < pref xs j ↔ k < j := by
  constructor
  · intro hj
    by_cases hn : j ≤ k
    · exact False.elim ((Nat.not_lt_of_ge (Nat.le_trans (prefix_mono hn) h.left)) hj)
    · omega
  · intro hj
    exact Nat.lt_of_lt_of_le h.right (prefix_mono hj)

theorem pick_cut {xs : List Nat} {r k s w : Nat}
    (hx : xs[k]? = some w) (hp : pick xs r = some (k, s)) :
    Cut xs r k ∧ r - pref xs k = s := by
  obtain ⟨hk, _⟩ := List.getElem?_eq_some_iff.mp hx
  obtain ⟨hs, he⟩ := (pick_iff hx s r).mp hp
  unfold pref
  refine ⟨⟨hk, ?_, ?_⟩, by omega⟩
  · unfold pref
    omega
  · unfold pref
    rw [List.take_add_one, hx]
    simp
    omega

/-- Exclusive-prefix bisection with a leading zero boundary. -/
def cudaLoop (xs : List Nat) (r lo hi : Nat) : Nat :=
  if hi - lo > 1 then
    let m := (lo + hi) / 2
    if pref xs m > r then cudaLoop xs r lo m else cudaLoop xs r m hi
  else lo
termination_by hi - lo
decreasing_by all_goals omega

theorem cuda_inv {xs : List Nat} {r k : Nat} (h : Cut xs r k)
    (lo hi : Nat) (left : lo ≤ k) (right : k < hi) :
    cudaLoop xs r lo hi = k := by
  rw [cudaLoop]
  split
  · dsimp only
    split
    · rename_i hit
      exact cuda_inv h lo ((lo + hi) / 2) left ((h.test _).mp hit)
    · rename_i miss
      have t := h.test ((lo + hi) / 2)
      exact cuda_inv h ((lo + hi) / 2) hi (by omega) right
  · omega
termination_by hi - lo
decreasing_by all_goals omega

def cuda (xs : List Nat) (r : Nat) := cudaLoop xs r 0 xs.length

/-- Parallel group comparison and minimum index reduction. -/
def ascendGroup (xs : List Nat) (r : Nat) :=
  let last := xs.length - 1
  (List.range xs.length).foldr
    (fun j acc => min (if pref xs (j + 1) > r then j else last) acc) last

theorem group_min {xs : List Nat} {r k : Nat} (h : Cut xs r k) (js : List Nat) :
    let last := xs.length - 1
    let ans := js.foldr (fun j acc => min (if pref xs (j + 1) > r then j else last) acc) last
    k ≤ ans ∧ (k ∈ js → ans = k) := by
  have hv := h.valid
  dsimp only
  induction js with
  | nil => simp; omega
  | cons j js ih =>
    rw [List.foldr_cons, List.mem_cons]
    have t := h.test (j + 1)
    constructor
    · exact Nat.le_min.mpr ⟨by split <;> omega, ih.1⟩
    · intro mem
      rcases mem with e | mem
      · subst j
        rw [ite_eq_left h.right, Nat.min_eq_left ih.1]
      · rw [ih.2 mem]
        split <;> omega

/-- Inclusive-upper-endpoint binary search over a fixed number of rounds. -/
def ascendLoop (xs : List Nat) (r : Nat) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | n + 1, lo, hi =>
    let m := (lo + hi) / 2
    if pref xs (m + 1) > r then ascendLoop xs r n lo m else ascendLoop xs r n (m + 1) hi

theorem ascend_inv {xs : List Nat} {r k : Nat} (h : Cut xs r k)
    (n lo hi : Nat) (left : lo ≤ k) (right : k ≤ hi) (span : hi - lo < 2 ^ n) :
    ascendLoop xs r n lo hi = k := by
  induction n generalizing lo hi with
  | zero => simp only [ascendLoop]; simp only [Nat.pow_zero] at span; omega
  | succ n ih =>
    rw [Nat.two_pow_succ] at span
    have t := h.test ((lo + hi) / 2 + 1)
    simp only [ascendLoop]
    split
    · apply ih <;> omega
    · apply ih <;> omega

def ascendSlot (levels : Nat) (xs : List Nat) (r : Nat) :=
  ascendLoop xs r levels 0 (xs.length - 1)

abbrev Groups := List (List Nat)
abbrev Search := List Nat → Nat → Nat

def execute (outer inner : Search) (gs : Groups) (r : Nat) : Option (Nat × Nat) :=
  let masses := gs.map List.sum
  let i := outer masses r
  (gs[i]?).map fun g => (i, inner g (r - pref masses i))

def Correct (f : Search) (xs : List Nat) : Prop :=
  ∀ {r k : Nat}, Cut xs r k → f xs r = k

theorem cuda_ok (xs : List Nat) : Correct cuda xs :=
  fun h => cuda_inv h 0 xs.length (Nat.zero_le _) h.valid

theorem outer_ok (xs : List Nat) : Correct ascendGroup xs :=
  fun h => (group_min h (List.range xs.length)).2 (List.mem_range.mpr h.valid)

theorem inner_ok (xs : List Nat) (n : Nat) (capacity : xs.length ≤ 2 ^ n) :
    Correct (ascendSlot n) xs := by
  intro r k h
  have bound := h.valid
  apply ascend_inv h n 0 (xs.length - 1) <;> omega

theorem refines (outer inner : Search) (gs : Groups) (r : Nat)
    (positive : r < (gs.map List.sum).sum)
    (ho : Correct outer (gs.map List.sum))
    (hi : ∀ g ∈ gs, Correct inner g) :
    execute outer inner gs r = draw gs r := by
  obtain ⟨i, s, total, hp, hm, hs⟩ := exists_pick positive
  obtain ⟨cut, rem⟩ := pick_cut hm hp
  rw [List.getElem?_map] at hm
  cases hg : gs[i]? with
  | none => simp [hg] at hm
  | some g =>
    have eq : g.sum = total := by simpa [hg] using hm
    have mem : g ∈ gs := by
      obtain ⟨_, h⟩ := List.getElem?_eq_some_iff.mp hg
      exact h ▸ List.getElem_mem ..
    obtain ⟨j, t, w, hq, hw, _⟩ := exists_pick (ws := g) (r := s) (by omega)
    have ctr := hi g mem (pick_cut hw hq).1
    unfold execute
    simp only [ho cut, hg, rem, Option.map_some, ctr]
    simp [draw, hp, hg, hq]

theorem both_refine (gs : Groups) (r levels : Nat)
    (valid : r < (gs.map List.sum).sum)
    (depth : ∀ g ∈ gs, g.length ≤ 2 ^ levels) :
    execute cuda cuda gs r = draw gs r ∧
    execute ascendGroup (ascendSlot levels) gs r = draw gs r :=
  ⟨refines _ _ _ _ valid (cuda_ok _) (fun g _ => cuda_ok g),
   refines _ _ _ _ valid (outer_ok _) (fun g hg => inner_ok g levels (depth g hg))⟩

def token (groupCount : Nat) (result : Option (Nat × Nat)) : Option Nat :=
  result.map (fun ij => ij.1 + groupCount * ij.2)

theorem same_token (gs : Groups) (r levels : Nat)
    (valid : r < (gs.map List.sum).sum)
    (depth : ∀ g ∈ gs, g.length ≤ 2 ^ levels) :
    token gs.length (execute cuda cuda gs r) =
    token gs.length (execute ascendGroup (ascendSlot levels) gs r) := by
  obtain ⟨g, n⟩ := both_refine gs r levels valid depth
  rw [g, n]

/-- Examples use the exact integer selector without invoking any device.
In each layout token 1 and token 2048 carry `2^30` units each; all other
tokens carry zero. -/
def half : Nat := 2 ^ 30
def zeros (n : Nat) := List.replicate n (0 : Nat)

def groups2048 : Groups :=
  (0 :: half :: zeros 78) :: (half :: zeros 79) :: List.replicate 2046 (zeros 80)

def groups4096 : Groups :=
  zeros 40 :: (half :: zeros 39) ::
    (List.replicate 2046 (zeros 40) ++ (half :: zeros 39) :: List.replicate 2047 (zeros 40))

theorem zero_sum (n : Nat) : (zeros n).sum = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold zeros at *
    simp [List.replicate_succ, ih]

/-- For every draw in the first half, two distinct group counts assign the same
probability row to different token IDs. -/
theorem layout_witness (r : Nat) (hr : r < half) :
    token 2048 (FixedSelection.draw groups2048 r) = some 2048 ∧
    token 4096 (FixedSelection.draw groups4096 r) = some 1 := by
  have h2 : FixedSelection.draw groups2048 r = some (0, 1) := by
    apply (FixedSelection.token_interval (gs := groups2048)
      (g := 0 :: half :: zeros 78) (i := 0) (j := 1) (w := half) (by rfl) (by rfl) r).mpr
    exact ⟨r, hr, by simp⟩
  have h4 : FixedSelection.draw groups4096 r = some (1, 0) := by
    apply (FixedSelection.token_interval (gs := groups4096)
      (g := half :: zeros 39) (i := 1) (j := 0) (w := half) (by rfl) (by rfl) r).mpr
    refine ⟨r, hr, ?_⟩
    change r = ((zeros 40).sum + 0) + (0 + r)
    rw [zero_sum]
    omega
  rw [h2, h4]
  constructor <;> rfl

def withPlateau : Groups := [[2, 0, 0, 0], [0, 0, 0, 0], [0, 3, 0, 0]]
#guard execute cuda cuda withPlateau 2 == some (2, 1)
#guard execute ascendGroup (ascendSlot 2) withPlateau 2 == some (2, 1)
#guard execute ascendGroup (ascendSlot 0) [[1]] 0 == some (0, 0)
#guard execute cuda cuda [[1]] 0 == some (0, 0)

#print axioms both_refine
#print axioms same_token
#print axioms layout_witness
end Sampling.TwoLevel
end
