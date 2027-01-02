import Std

namespace Refinement437.PR856

def scale : Nat := 2147483648
def cap (w : Nat) := min w (scale - 1)
def topBudget (raw : Nat) := raw + 1
def topK (k prefixLength : Nat) := min k prefixLength

-- The published FP32 probability is clipped at one. In scaled units this is
-- min raw scale. Saturation to scale-1 is reserved for the final draw.
theorem clip_invariant (raw : Nat) : cap (min raw scale) = cap raw := by
  unfold cap scale
  omega

theorem zero_iff (raw : Nat) : cap raw = 0 ↔ raw = 0 := by
  unfold cap scale
  omega

theorem unsaturated_histogram : cap scale ≠ scale := by decide

-- A certificate for the selected Top-P boundary group. Integer mass at/below
-- floor(p*S) does not yet exhaust the budget. A tied group uses the FP32
-- quota computed by the device, so no equality with ideal real ceil is assumed.
theorem crossing (floorP before after : Nat) :
    (before < topBudget floorP ∧ topBudget floorP ≤ after) ↔
      (before ≤ floorP ∧ floorP < after) := by
  unfold topBudget
  omega

theorem filter_intersection (i k m before quota : Nat) :
    i < topK (min k m) (before + quota) ↔
      i < k ∧ i < m ∧ i < before + quota := by
  unfold topK
  omega

theorem skip_p (k topUpper mass floorP : Nat)
    (bound : mass ≤ topUpper * k) (skip : topUpper * k < topBudget floorP) :
    mass < topBudget floorP :=
  Nat.lt_of_le_of_lt bound skip

-- A residue y has one preimage j*m+y per complete block below the cutoff.
def cutoff (maximum m : Nat) := maximum / m * m

theorem block_iff (maximum m j y : Nat) (_hm : 0 < m) (hy : y < m) :
    j * m + y < cutoff maximum m ↔ j < maximum / m := by
  unfold cutoff
  constructor
  · intro h
    apply Nat.lt_of_not_ge
    intro bad
    have h' := Nat.mul_le_mul_right m (show maximum / m ≤ j by omega)
    omega
  · intro h
    have h' := Nat.mul_le_mul_right m (show j + 1 ≤ maximum / m by omega)
    rw [Nat.add_mul, Nat.one_mul] at h'
    omega

theorem residue (maximum m x y : Nat) (hm : 0 < m) (hy : y < m) :
    (x < cutoff maximum m ∧ x % m = y) ↔
      ∃ j < maximum / m, x = j * m + y := by
  constructor
  · rintro ⟨hlt, rfl⟩
    have e : x = x / m * m + x % m := by
      rw [Nat.mul_comm, Nat.add_comm]
      exact (Nat.mod_add_div x m).symm
    exact ⟨x / m, (block_iff maximum m (x / m) (x % m) hm hy).mp (by rwa [← e]), e⟩
  · rintro ⟨j, hj, rfl⟩
    exact ⟨(block_iff maximum m j y hm hy).mpr hj, by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hy]⟩

theorem positive_cut (maximum m : Nat) (low : 0 < m) (high : m ≤ maximum) :
    0 < cutoff maximum m ∧ cutoff maximum m ≤ maximum := by
  unfold cutoff
  exact ⟨Nat.mul_pos (Nat.div_pos high low) low, Nat.div_mul_le_self maximum m⟩

-- Sequence separation holds in mathematical integer coordinates. Actual
-- counters still need their machine word and supported position bounds.
theorem seq_separate (i j : Nat) : 3 * i ≠ 3 * j + 2 := by omega

theorem draft_key (seed : Nat) (_h : seed < 2 ^ 64) :
    (seed + 1000000007) % (2 ^ 64) ≠ seed := by omega

theorem draft_positions (p q s t : Nat) (hp : p < 10000019) (hq : q < 10000019) :
    p + (s + 1) * 10000019 = q + (t + 1) * 10000019 ↔ p = q ∧ s = t := by omega

theorem outside_domain_collision :
    (10000019 : Nat) + (0 + 1) * 10000019 = 0 + (1 + 1) * 10000019 := by decide

theorem slot_geometry (g j : Nat) (hg : g < 2048) (hj : j < 128) :
    (g + j * 2048 < 163840 ↔ j < 80) ∧ g + j * 2048 < 262144 := by omega

theorem height_range (p q : Int) (hp : 0 ≤ p ∧ p ≤ 9000000000000000000)
    (hq : 0 ≤ q ∧ q ≤ 9000000000000000000) :
    -(2 ^ 63) ≤ p - q ∧ p - q < 2 ^ 63 := by omega

theorem products (x y : Nat) (hx : x ≤ 3000000000) (hy : y ≤ 3000000000) :
    x * y ≤ 9000000000000000000 :=
  Nat.mul_le_mul hx hy

-- The last column is always marked false, including the all-accepted case.
def acceptedRun : List Bool → Nat
  | true :: rest => 1 + acceptedRun rest
  | _ => 0

theorem committed (xs : List Bool) :
    1 ≤ acceptedRun (xs ++ [false]) + 1 ∧
    acceptedRun (xs ++ [false]) + 1 ≤ xs.length + 1 := by
  induction xs with
  | nil => decide
  | cons b xs ih => cases b <;> simp [acceptedRun] <;> omega

#print axioms clip_invariant
#print axioms crossing
#print axioms filter_intersection
#print axioms residue
#print axioms draft_positions
#print axioms slot_geometry
#print axioms height_range
#print axioms products
#print axioms committed
end Refinement437.PR856
