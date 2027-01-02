import Refinement437.Extracted

/- The producer of Extracted.lean is inside the trust boundary. Its subset
   treats CDF loads and reductions as exact prefix sums. Theorems below are
   universally quantified over data and are independent of sample traces. -/
namespace Refinement437.SourceProof
open _root_.TwoLevel Refinement437.Extracted

-- Every finite nonnegative binary32 value up to one has this encoding in
-- units of 2^-149. The subnormals and the smallest normals share shift zero.
def Binary32Unit (u : Nat) : Prop :=
  u ≤ 2 ^ 149 ∧ ∃ m e : Nat, m < 2 ^ 24 ∧ (e = 0 ∨ 2 ^ 23 ≤ m) ∧ u = m * 2 ^ e

theorem predecessor {u : Nat} (h : Binary32Unit u) :
    u = 2 ^ 149 ∨ u ≤ 2 ^ 149 - 2 ^ 125 := by
  obtain ⟨hu, m, e, hm, h0, eq⟩ := h
  by_cases lo : e ≤ 125
  · have cap := Nat.mul_le_mul (show m ≤ 2 ^ 24 - 1 by omega)
      (Nat.pow_le_pow_right (by decide : 0 < 2) lo)
    right
    omega
  · have lower := Nat.mul_le_mul (show 2 ^ 23 ≤ m by omega)
      (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 126 ≤ e))
    left
    omega

def units (u : Nat) := min (u / 2 ^ 118) (2 ^ 31 - 1)

theorem fixed_weight {u : Nat} (h : Binary32Unit u) :
    cudaWeight u = units u ∧ npuWeight u = units u ∧
    (units u > 0 ↔ u ≥ 2 ^ 118) := by
  have hu := h.1
  have gap := predecessor h
  have no_wrap : u / 2 ^ 118 < 2 ^ 32 := by omega
  unfold cudaWeight npuWeight units
  rw [Nat.mod_eq_of_lt no_wrap]
  split <;> omega

-- Modulo-32 accumulation and the no-wrap premise for unsigned prefix sums.
def add32 (x y : Nat) := (x + y) % 2 ^ 32

theorem scan32 (xs : List Nat) :
    xs.foldr add32 0 = xs.sum % 2 ^ 32 := by
  induction xs with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.foldr_cons, List.sum_cons, ih, add32, Nat.add_mod_mod]

theorem prefix32 (xs : List Nat) (i : Nat) (h : xs.sum < 2 ^ 32) :
    (xs.take i).foldr add32 0 = pref xs i := by
  have a := List.take_append_drop i xs
  have b := congrArg List.sum a
  rw [List.sum_append] at b
  rw [scan32, Nat.mod_eq_of_lt (by omega)]
  rfl

theorem padded (g n s v : Nat) (positive : 0 < v) :
    safeAddress g n s v < v ∧ (g + s * n < v → safeAddress g n s v = g + s * n) := by
  unfold safeAddress
  split <;> omega

-- This condition is satisfied for BOTH of the stage widths used at launch.
theorem eight_wide (b : Nat) :
    8 * min 256 (b / 8) ≤ min 8192 b ∧ 8 * min 256 (b / 8) ≤ min 2048 b := by omega

theorem retained_order (item lane t : Nat) :
    lseIndex item lane t = filterIndex item lane t := by rfl

-- The loop budget decreases with the CUDA interval. Zero fuel is reached
-- only after the range has one element; its left endpoint is the answer.
def gpu (xs : List Nat) (r : Nat) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | n + 1, lo, hi => match cudaNext xs r lo hi with
    | none => lo
    | some (a, b) => gpu xs r n a b

theorem gpu_loop (xs : List Nat) (r fuel lo hi : Nat) (bound : hi - lo ≤ fuel + 1) :
    gpu xs r fuel lo hi = cudaLoop xs r lo hi := by
  induction fuel generalizing lo hi with
  | zero =>
    rw [cudaLoop]
    simp [gpu, show ¬hi - lo > 1 by omega]
  | succ fuel ih =>
    rw [cudaLoop, gpu]
    by_cases run : hi - lo > 1
    · by_cases cross : pref xs ((lo + hi) / 2) > r
      · simp only [cudaNext, run, cross, ite_true]
        exact ih _ _ (by omega)
      · simp only [cudaNext, run, cross, ite_true, ite_false]
        exact ih _ _ (by omega)
    · simp [cudaNext, run]

def npu (xs : List Nat) (r : Nat) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | n + 1, lo, hi =>
    let next := npuNext xs r lo hi
    npu xs r n next.1 next.2

theorem npu_loop (xs : List Nat) (r n lo hi : Nat) :
    npu xs r n lo hi = ascendLoop xs r n lo hi := by
  induction n generalizing lo hi with
  | zero => rfl
  | succ n ih =>
    simp only [npu, npuNext, ascendLoop]
    split <;> apply ih

theorem remainder_eq (xs : List Nat) (r g : Nat) : npuRest xs r g = cudaRest xs r g := by
  unfold npuRest cudaRest
  cases g with
  | zero => simp [pref]
  | succ g => simp

def select (outer inner : Search) (rest : List Nat → Nat → Nat → Nat)
    (decode : Nat → Nat → Nat → Nat) (gs : Groups) (r : Nat) :=
  let ms := gs.map List.sum
  let i := outer ms r
  (gs[i]?).map fun g => decode i gs.length (inner g (rest ms r i))

def cudaSelect := select (fun xs r => gpu xs r xs.length 0 xs.length)
  (fun xs r => gpu xs r xs.length 0 xs.length) cudaRest cudaID

def npuSelect (levels : Nat) :=
  select npuGroup (fun xs r => npu xs r levels 0 (xs.length - 1)) npuRest npuID

theorem selector_refinement (gs : Groups) (r levels : Nat)
    (valid : r < (gs.map List.sum).sum)
    (depth : ∀ g ∈ gs, g.length ≤ 2 ^ levels) :
    cudaSelect gs r = token gs.length (_root_.FixedSelection.draw gs r) ∧
    npuSelect levels gs r = token gs.length (_root_.FixedSelection.draw gs r) := by
  obtain ⟨hc, hn⟩ := both_refine gs r levels valid depth
  have cg : (fun xs r => gpu xs r xs.length 0 xs.length) = cuda := by
    funext xs t
    exact gpu_loop _ _ _ _ _ (by omega)
  have ng : (fun xs r => npu xs r levels 0 (xs.length - 1)) = ascendSlot levels := by
    funext xs t
    exact npu_loop _ _ _ _ _
  have dr : npuRest = cudaRest := by funext xs x i; exact remainder_eq xs x i
  have id : npuID = cudaID := by funext g n s; simp [npuID, cudaID, Nat.mul_comm]
  have sel (o i : Search) : select o i cudaRest cudaID gs r =
      token gs.length (execute o i gs r) := by
    simp [select, cudaRest, cudaID, token, execute, Function.comp_def]
  have outer : npuGroup = ascendGroup := rfl
  unfold cudaSelect npuSelect
  rw [cg, ng, dr, id, outer, sel, sel, hc, hn]
  exact ⟨rfl, rfl⟩

#print axioms fixed_weight
#print axioms prefix32
#print axioms padded
#print axioms eight_wide
#print axioms selector_refinement
end Refinement437.SourceProof
