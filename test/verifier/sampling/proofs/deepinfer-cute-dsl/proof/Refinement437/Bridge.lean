import Refinement437.FixedSelection
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/- Conditional refinement of integer sampling. No hardware, compiler, random
   generator or concrete backend is assumed to satisfy the hypotheses. -/
namespace Refinement437.Layout
open _root_.FixedSelection

abbrev Groups := List (List Nat)
def total (gs : Groups) := (gs.map List.sum).sum
def startAt (gs : Groups) (g : List Nat) (i j : Nat) :=
  ((gs.map List.sum).take i).sum + (g.take j).sum

theorem end_le {xs : List Nat} {i w : Nat} (h : xs[i]? = some w) :
    (xs.take i).sum + w ≤ xs.sum := by
  have t := congrArg List.sum (List.take_append_drop (i + 1) xs)
  rw [List.sum_append, List.take_add_one, h] at t
  simp at t
  omega

-- The strided index map is bijective on valid cells. Bounds and padding
-- must still be checked for the physical tiling and machine-sized indices.
theorem token_roundtrip (n x : Nat) : x % n + n * (x / n) = x :=
  Nat.mod_add_div x n

theorem slot_roundtrip {n i : Nat} (j : Nat) (hi : i < n) :
    (i + n * j) % n = i ∧ (i + n * j) / n = j := by
  have hn : 0 < n := by omega
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi,
      Nat.add_mul_div_left i j hn, Nat.div_eq_of_lt hi, Nat.zero_add]
  exact ⟨rfl, rfl⟩

-- A backend can discharge these two inequalities by proving its scans correct.
theorem refines {gs : Groups} {g : List Nat} {i j w r : Nat}
    (hg : gs[i]? = some g) (hw : g[j]? = some w)
    (coarse : ((gs.map List.sum).take i).sum ≤ r)
    (fine : let t := r - ((gs.map List.sum).take i).sum
            (g.take j).sum ≤ t ∧ t < (g.take j).sum + w) :
    draw gs r = some (i, j) ∧ 0 < w := by
  dsimp only at fine
  refine ⟨(token_interval hg hw r).mpr ?_, by omega⟩
  exact ⟨r - ((gs.map List.sum).take i).sum - (g.take j).sum, by omega, by omega⟩

-- r is an integer in [0, total).  Each logical location owns exactly w points.
def hits (gs : Groups) (i j : Nat) : Finset Nat :=
  (Finset.range (total gs)).filter (fun r => draw gs r = some (i, j))

theorem count {gs : Groups} {g : List Nat} {i j w : Nat}
    (hg : gs[i]? = some g) (hw : g[j]? = some w) :
    (hits gs i j).card = w := by
  have hm : (gs.map List.sum)[i]? = some g.sum := by simp [hg]
  have cap : startAt gs g i j + w ≤ total gs := by
    have h1 := end_le hm
    have h2 := end_le hw
    unfold startAt total
    omega
  have h : hits gs i j = Finset.Ico (startAt gs g i j) (startAt gs g i j + w) := by
    ext r
    simp only [hits, Finset.mem_filter, Finset.mem_range, Finset.mem_Ico,
      token_interval hg hw r]
    unfold startAt at *
    constructor
    · rintro ⟨_, t, ht, hr⟩
      omega
    · intro hi
      exact ⟨by omega, r - ((gs.map List.sum).take i).sum - (g.take j).sum, by omega, by omega⟩
  rw [h, Nat.card_Ico]
  omega

-- A token at a unique location in each layout has the same probability if its
-- weight and the total agree. This permits distinct layouts and draw mappings.
theorem same_probability {as_ bs : Groups} {a b : List Nat} {i j k l w : Nat}
    (ha : as_[i]? = some a) (hwa : a[j]? = some w)
    (hb : bs[k]? = some b) (hwb : b[l]? = some w)
    (equalTotal : total as_ = total bs) (positive : 0 < total as_) :
    0 < total bs ∧
    ((hits as_ i j).card : ℚ) / total as_ = ((hits bs k l).card : ℚ) / total bs := by
  rw [count ha hwa, count hb hwb, ← equalTotal]
  exact ⟨positive, rfl⟩

-- Token 0, 1, 2 have unit weights. With two groups the order is 0, 2, 1.
-- With three groups the order is 0, 1, 2.
def token (n : Nat) (gs : Groups) (r : Nat) : Option Nat :=
  (draw gs r).map fun z => z.1 + n * z.2

theorem same_draw_different_token :
    token 2 [[1, 1], [1]] 1 = some 2 ∧
    token 3 [[1], [1], [1]] 1 = some 1 := by decide +kernel

#print axioms token_roundtrip
#print axioms slot_roundtrip
#print axioms refines
#print axioms count
#print axioms same_probability
#print axioms same_draw_different_token
end Refinement437.Layout
