import Std

/-! One specification for every deterministic ordered inverse-CDF draw.
Fix one row, its filter and its token order. V is the vocabulary size,
M is the number of equally likely coins, and e is an integer error budget.
For a normalized law p, cut j = ceil(M * sum_{i < j} p i).
Equal adjacent cuts are allowed. No kernel source is imported. -/
namespace ReusableCDF
set_option autoImplicit false

structure Grid (V M : Nat) where
  cut : Nat → Nat
  zero : cut 0 = 0
  total : cut V = M
  mono : ∀ {i j}, i ≤ j → j ≤ V → cut i ≤ cut j

variable {V M : Nat} (g : Grid V M) (f : Nat → Nat) (e : Nat)

/-- These two properties concern the implementation on the actual coin grid. -/
def Ordered (m : Nat) (impl : Nat → Nat) : Prop :=
  ∀ a b, a ≤ b → b < m → impl a ≤ impl b

def InRange (v m : Nat) (impl : Nat → Nat) : Prop :=
  ∀ k, k < m → impl k < v

/-- Only displacement relative to the exact grid is measured here.
If e is positive, support and mask constraints must be checked separately. -/
def Close : Prop :=
  ∀ k, k < M → g.cut (f k) ≤ k + e ∧ k < g.cut (f k + 1) + e

/-- At most two probes per interior cut. Endpoints follow from InRange. -/
def BoundaryChecks : Prop :=
  ∀ j, 0 < j → j < V →
    (e < g.cut j → f (g.cut j - e - 1) < j) ∧
    (g.cut j + e < M → j ≤ f (g.cut j + e))

/-- Given the implementation obligations, boundary probes are sufficient
and necessary for pointwise compliance on the entire grid. -/
theorem boundary_iff (ordered : Ordered M f) (valid : InRange V M f) :
    BoundaryChecks g f e ↔ Close g f e := by
  constructor
  · intro tests k hk
    have hi := valid k hk
    constructor
    · apply Classical.byContradiction; intro h
      have before := (tests (f k) (by
        apply Classical.byContradiction; intro hz
        have heq : f k = 0 := by omega
        rw [heq, g.zero] at h
        omega) hi).1 (by omega)
      have top := g.mono (Nat.le_of_lt hi) (Nat.le_refl _)
      rw [g.total] at top
      have ahead := ordered k (g.cut (f k) - e - 1) (by omega) (by omega)
      omega
    · apply Classical.byContradiction; intro h
      have hj : f k + 1 < V := by
        apply Classical.byContradiction; intro hj
        have heq : f k + 1 = V := by omega
        rw [heq, g.total] at h
        omega
      have after := (tests (f k + 1) (by omega) hj).2 (by omega)
      have behind := ordered (g.cut (f k + 1) + e) k (by omega) hk
      omega
  · intro all j _ hj
    have top := g.mono (Nat.le_of_lt hj) (Nat.le_refl _)
    rw [g.total] at top
    constructor
    · intro cut
      let k := g.cut j - e - 1
      have hk : k < M := by unfold k; omega
      have lower := (all k hk).1
      apply Classical.byContradiction; intro h
      have hmono := g.mono (show j ≤ f k by unfold k; omega) (Nat.le_of_lt (valid k hk))
      unfold k at *
      omega
    · intro hk
      have upper := (all (g.cut j + e) hk).2
      apply Classical.byContradiction; intro h
      have hmono := g.mono (show f (g.cut j + e) + 1 ≤ j by omega) (Nat.le_of_lt hj)
      omega

/-- Number of coins below m returning a token in [0,j). -/
def countBefore (impl : Nat → Nat) (j : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => countBefore impl j m + if impl m < j then 1 else 0

/-- The probability-law bound does not require monotonicity once the full
pointwise property is established. The bound is in grid points, not token IDs. -/
theorem prefix_bound (valid : InRange V M f) (close : Close g f e)
    {j : Nat} (hj : j ≤ V) :
    g.cut j ≤ countBefore f j M + e ∧ countBefore f j M ≤ g.cut j + e := by
  have aux : ∀ m, m ≤ M →
      min m (g.cut j - e) ≤ countBefore f j m ∧
      countBefore f j m ≤ min m (g.cut j + e) := by
    intro m
    induction m with
    | zero => simp [countBefore]
    | succ m ih =>
      intro hm
      obtain ⟨lo,hi⟩ := ih (by omega)
      obtain ⟨a,b⟩ := close m hm
      simp only [countBefore]
      split
      · rename_i lt
        have upper := g.mono (show f m + 1 ≤ j by omega) hj
        omega
      · rename_i ge
        have lower := g.mono (show j ≤ f m by omega) (Nat.le_of_lt (valid m hm))
        omega
  have top := g.mono hj (Nat.le_refl _)
  rw [g.total] at top
  obtain ⟨a,b⟩ := aux M (Nat.le_refl _)
  omega

def hits (impl : Nat → Nat) (i : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => hits impl i m + if impl m = i then 1 else 0

theorem split_count (i m : Nat) :
    countBefore f (i+1) m = countBefore f i m + hits f i m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [countBefore, hits, ih]
    split <;> split <;> split <;> omega

/-- Any one token's count can differ by at most twice the cut error.
At e=0 this recovers the exact discrete law. -/
theorem token_bound (valid : InRange V M f) (close : Close g f e)
    {i : Nat} (hi : i < V) :
    let ideal := g.cut (i+1) - g.cut i
    ideal ≤ hits f i M + 2*e ∧ hits f i M ≤ ideal + 2*e := by
  have h0 := prefix_bound g f e valid close (Nat.le_of_lt hi)
  have h1 := prefix_bound g f e valid close (show i+1 ≤ V from hi)
  rw [split_count] at h1
  dsimp only
  omega

/-- With zero budget, conforming deterministic draws agree coin-for-coin
for this one fixed token order and endpoint convention. -/
theorem agree (h : Nat → Nat) (fv : InRange V M f) (hv : InRange V M h)
    (cf : Close g f 0) (ch : Close g h 0) (k : Nat) (hk : k < M) : f k = h k := by
  have a := cf k hk
  have b := ch k hk
  rcases Nat.lt_trichotomy (f k) (h k) with lt|eq|gt
  · have t := g.mono (show f k + 1 ≤ h k by omega) (Nat.le_of_lt (hv k hk))
    omega
  · exact eq
  · have t := g.mono (show h k + 1 ≤ f k by omega) (Nat.le_of_lt (fv k hk))
    omega

end ReusableCDF
